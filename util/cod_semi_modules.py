"""Chapter 4 Semi-Supervised COD Modules built on UniMatch-V2 (TPAMI 2025).

Three modular, independently ablatable non-COD-inspired components tailored to
the specific failure modes of semi-supervised Camouflaged Object Detection:

1. DecoupledDynamicThreshold (FreeMatch-inspired):
   Tracks class-specific EMA confidence statistics for camouflaged foreground vs.
   background so camouflaged foreground targets (whose probabilities are naturally
   lower than salient objects) are not filtered out by a rigid 0.95 threshold.

2. RotationConsistencyPurifier (CamoTeacher-inspired, lossless rot90):
   Performs lossless 90/180/270-degree rotation consistency on the EMA teacher
   without interpolation blur or black padding borders, producing (a) denoised
   ensemble pseudo-labels, (b) pixel-wise reliability weights, and (c) instance-
   wise quality weights to suppress confirmation bias.

3. CleanPrototypeContrastiveLoss (U2PL / PixCon-inspired):
   Maintains contamination-free EMA foreground/background prototypes updated
   STRICTLY from correctly classified labeled GT pixels, and regularizes ambiguous
   boundary pixels on unlabeled strong views via temperature-scaled cosine
   prototype alignment (zero extra inference cost).

Also provides CODStructureLoss for clean labeled supervision (boundary-weighted
CE + foreground weighted Soft IoU).
"""

import random
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class CODStructureLoss(nn.Module):
    """Boundary-weighted Cross-Entropy + Foreground Weighted Soft IoU for 2-class COD logits.

    Intended strictly for labeled ground-truth masks (do NOT apply spatial boundary
    pooling across CutMix seams on noisy pseudo-labels).
    """

    def __init__(self, ignore_index: int = 255, boundary_weight: float = 5.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.boundary_weight = boundary_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        target_clean = target.clone()
        target_clean[~valid] = 0
        target_f = target_clean.float().unsqueeze(1)

        # Boundary emphasis around true GT contours
        weit = 1.0 + self.boundary_weight * torch.abs(
            F.avg_pool2d(target_f, kernel_size=31, stride=1, padding=15) - target_f
        )
        weit = weit.squeeze(1) * valid.float()

        ce_map = F.cross_entropy(logits, target_clean, reduction='none')
        wbce = (ce_map * weit).sum() / weit.sum().clamp(min=1.0)

        prob_fg = torch.softmax(logits, dim=1)[:, 1]
        inter = (prob_fg * target_clean.float() * weit).sum()
        union = ((prob_fg + target_clean.float()) * weit).sum()
        wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)

        return wbce + wiou


class DecoupledDynamicThreshold:
    """Module 1: Foreground-Background Decoupled Dynamic Confidence Thresholding.

    Maintains separate EMA confidence estimates (tau_bg, tau_fg) synchronized across
    DDP ranks. Camouflaged objects typically exhibit lower peak confidence than the
    background; decoupling thresholds preserves high foreground recall while keeping
    background filtering strict to prevent false positives.
    """

    def __init__(
        self,
        momentum: float = 0.99,
        bg_init: float = 0.95,
        fg_init: float = 0.75,
        bg_bounds=(0.92, 0.98),
        fg_bounds=(0.65, 0.88),
        fg_scale: float = 0.95,
        warmup_iters: int = 200,
    ):
        self.momentum = momentum
        self.tau_bg = float(bg_init)
        self.tau_fg = float(fg_init)
        self.bg_bounds = bg_bounds
        self.fg_bounds = fg_bounds
        self.fg_scale = fg_scale
        self.warmup_iters = warmup_iters
        self.step_count = 0

    @torch.no_grad()
    def update(self, conf: torch.Tensor, mask: torch.Tensor, ignore_mask: torch.Tensor):
        """Update EMA class confidence statistics using the current weak unlabeled batch."""
        valid = ignore_mask != 255
        bg_sel = valid & (mask == 0)
        fg_sel = valid & (mask == 1)

        stats = torch.tensor(
            [
                conf[bg_sel].sum().item() if bg_sel.any() else 0.0,
                float(bg_sel.sum().item()),
                conf[fg_sel].sum().item() if fg_sel.any() else 0.0,
                float(fg_sel.sum().item()),
            ],
            dtype=torch.float64,
            device=conf.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        bg_sum, bg_cnt, fg_sum, fg_cnt = stats.tolist()
        m = self.momentum
        if bg_cnt > 10.0:
            batch_bg = bg_sum / bg_cnt
            self.tau_bg = m * self.tau_bg + (1.0 - m) * batch_bg
        if fg_cnt > 10.0:
            batch_fg = fg_sum / fg_cnt
            self.tau_fg = m * self.tau_fg + (1.0 - m) * batch_fg

        self.step_count += 1

    def get_thresholds(self):
        # Gradually ramp foreground threshold from lower bound during warmup
        bg_th = min(max(self.tau_bg, self.bg_bounds[0]), self.bg_bounds[1])
        fg_raw = self.tau_fg * self.fg_scale
        fg_th = min(max(fg_raw, self.fg_bounds[0]), self.fg_bounds[1])
        if self.warmup_iters > 0 and self.step_count < self.warmup_iters:
            alpha = self.step_count / float(self.warmup_iters)
            fg_th = self.fg_bounds[0] + alpha * (fg_th - self.fg_bounds[0])
        return bg_th, fg_th

    def build_valid_mask(
        self, conf: torch.Tensor, mask: torch.Tensor, ignore_mask: torch.Tensor
    ) -> torch.Tensor:
        bg_th, fg_th = self.get_thresholds()
        keep_bg = (mask == 0) & (conf >= bg_th)
        keep_fg = (mask == 1) & (conf >= fg_th)
        return (keep_bg | keep_fg) & (ignore_mask != 255)

    def state_dict(self):
        return {
            'tau_bg': self.tau_bg,
            'tau_fg': self.tau_fg,
            'step_count': self.step_count,
        }

    def load_state_dict(self, state):
        self.tau_bg = float(state.get('tau_bg', self.tau_bg))
        self.tau_fg = float(state.get('tau_fg', self.tau_fg))
        self.step_count = int(state.get('step_count', self.step_count))


class RotationConsistencyPurifier:
    """Module 2: Lossless Dual-Rotation Consistency Pseudo-Label Purification.

    Inspired by CamoTeacher (ECCV 2024), but uses exact lossless 90/180/270-degree
    tensor rotations (`torch.rot90`) instead of arbitrary-angle affine warps, avoiding
    interpolation blur and black-border artifacts.

    Outputs:
    - probs_ens: [B, 2, H, W] ensemble pseudo-probabilities from original + rotated views
    - pixel_weight: [B, H, W] pixel-wise consistency weight in (0, 1]
    - inst_weight: [B, 1, 1] instance-wise reliability weight in [min_inst_weight, 1.0]
    """

    def __init__(self, pixel_gamma: float = 2.0, min_inst_weight: float = 0.25):
        self.pixel_gamma = pixel_gamma
        self.min_inst_weight = min_inst_weight

    @torch.no_grad()
    def __call__(self, teacher_model: nn.Module, img_u_w: torch.Tensor):
        k = random.choice((1, 2, 3))
        img_rot = torch.rot90(img_u_w, k=k, dims=(-2, -1))

        logits_orig = teacher_model(img_u_w)
        logits_rot = teacher_model(img_rot)
        if isinstance(logits_orig, (tuple, list)):
            logits_orig = logits_orig[0]
        if isinstance(logits_rot, (tuple, list)):
            logits_rot = logits_rot[0]

        probs_orig = torch.softmax(logits_orig, dim=1)
        probs_rot_aligned = torch.rot90(torch.softmax(logits_rot, dim=1), k=-k, dims=(-2, -1))

        # 1. Denoised ensemble probability
        probs_ens = 0.5 * (probs_orig + probs_rot_aligned)

        # 2. Pixel-wise consistency weight (suppresses inconsistent boundary noise)
        diff_fg = torch.abs(probs_orig[:, 1] - probs_rot_aligned[:, 1])  # [B, H, W]
        pixel_weight = torch.exp(-self.pixel_gamma * diff_fg)

        # 3. Instance-wise soft-Dice consistency across the two rotated views
        p1 = probs_orig[:, 1]
        p2 = probs_rot_aligned[:, 1]
        inter = (p1 * p2).sum(dim=(1, 2))
        denom = p1.sum(dim=(1, 2)) + p2.sum(dim=(1, 2))
        # When both views predict almost empty foreground, fall back to pixel agreement
        soft_dice = (2.0 * inter + 1.0) / (denom + 1.0)
        mean_agree = (1.0 - diff_fg.mean(dim=(1, 2))).clamp(0.0, 1.0)
        inst_score = torch.where(denom > 20.0, soft_dice, mean_agree)
        inst_weight = inst_score.clamp(min=self.min_inst_weight, max=1.0).view(-1, 1, 1)

        return probs_ens, pixel_weight, inst_weight


class CleanPrototypeContrastiveLoss(nn.Module):
    """Module 3: Clean-Positive Prototype Memory Bank for Ambiguous Boundary Regularization.

    Inspired by U2PL (CVPR 2022) and PixCon (2026):
    - Updates foreground/background class prototypes STRICTLY from labeled GT pixels
      that the student already classifies correctly (zero pseudo-label contamination).
    - Computes cosine prototype similarity on unlabeled strong-view embeddings at
      decoder feature resolution and supervises ambiguous/boundary pixels with soft
      detached teacher probabilities.
    """

    def __init__(
        self,
        feat_dim: int = 64,
        momentum: float = 0.99,
        temperature: float = 0.2,
        ambig_low: float = 0.45,
        ambig_high: float = 0.92,
        max_samples_per_batch: int = 2048,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.temperature = temperature
        self.ambig_low = ambig_low
        self.ambig_high = ambig_high
        self.max_samples_per_batch = max_samples_per_batch

        self.register_buffer('prototypes', torch.zeros(2, feat_dim))
        self.register_buffer('initialized', torch.zeros(2, dtype=torch.bool))

    @torch.no_grad()
    def update_prototypes(
        self, feat_l: torch.Tensor, pred_l: torch.Tensor, mask_l: torch.Tensor
    ):
        """Update clean prototypes using correctly classified labeled GT pixels only."""
        h_f, w_f = feat_l.shape[-2], feat_l.shape[-1]
        feat_norm = F.normalize(feat_l.detach(), dim=1)  # [B, D, h_f, w_f]

        mask_ds = F.interpolate(
            mask_l.unsqueeze(1).float(), size=(h_f, w_f), mode='nearest'
        ).squeeze(1).long()
        pred_ds = F.interpolate(
            pred_l.detach(), size=(h_f, w_f), mode='bilinear', align_corners=False
        ).argmax(dim=1)

        valid = mask_ds != 255
        correct = (pred_ds == mask_ds) & valid

        for cls_id in (0, 1):
            sel = correct & (mask_ds == cls_id)
            if sel.any():
                # [B, D, h, w] -> [N, D]
                cls_feats = feat_norm.permute(0, 2, 3, 1)[sel]
                sum_vec = cls_feats.sum(dim=0).double()
                cnt = torch.tensor([float(cls_feats.shape[0])], dtype=torch.float64, device=feat_l.device)
            else:
                sum_vec = torch.zeros(self.feat_dim, dtype=torch.float64, device=feat_l.device)
                cnt = torch.zeros(1, dtype=torch.float64, device=feat_l.device)

            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sum_vec, op=dist.ReduceOp.SUM)
                dist.all_reduce(cnt, op=dist.ReduceOp.SUM)

            if cnt.item() >= 8.0:
                mean_proto = F.normalize((sum_vec / cnt.item()).float(), dim=0)
                if not self.initialized[cls_id]:
                    self.prototypes[cls_id].copy_(mean_proto)
                    self.initialized[cls_id] = True
                else:
                    updated = self.momentum * self.prototypes[cls_id] + (1.0 - self.momentum) * mean_proto
                    self.prototypes[cls_id].copy_(F.normalize(updated, dim=0))

    def forward(
        self,
        feat_u: torch.Tensor,
        probs_u_teacher: torch.Tensor,
        ignore_mask: torch.Tensor,
        pixel_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply prototype alignment loss on ambiguous & boundary unlabeled pixels."""
        if not bool(self.initialized.all().item()):
            return feat_u.sum() * 0.0

        h_f, w_f = feat_u.shape[-2], feat_u.shape[-1]
        feat_norm = F.normalize(feat_u, dim=1)  # [B, D, h_f, w_f]

        probs_ds = F.interpolate(
            probs_u_teacher.detach(), size=(h_f, w_f), mode='bilinear', align_corners=False
        )
        conf_ds, pseudo_ds = probs_ds.max(dim=1)  # [B, h_f, w_f]
        ignore_ds = F.interpolate(
            ignore_mask.unsqueeze(1).float(), size=(h_f, w_f), mode='nearest'
        ).squeeze(1).long()

        # Detect morphological boundary band around pseudo-mask
        fg_bin = (pseudo_ds == 1).float().unsqueeze(1)
        dil = F.max_pool2d(fg_bin, kernel_size=5, stride=1, padding=2)
        ero = -F.max_pool2d(-fg_bin, kernel_size=5, stride=1, padding=2)
        boundary_band = ((dil - ero).squeeze(1) > 0.5)

        # Target ambiguous pixels (neither garbage noise nor trivially confident interior)
        # OR pixels lying on the camouflaged boundary band
        ambig_mask = (
            (ignore_ds != 255)
            & (((conf_ds >= self.ambig_low) & (conf_ds < self.ambig_high)) | (boundary_band & (conf_ds >= self.ambig_low)))
        )

        if not ambig_mask.any():
            return feat_u.sum() * 0.0

        # Extract masked embeddings and soft targets
        feats_flat = feat_norm.permute(0, 2, 3, 1)[ambig_mask]  # [N, D]
        targets_soft = probs_ds.permute(0, 2, 3, 1)[ambig_mask]  # [N, 2]
        if pixel_weight is not None:
            pw_ds = F.interpolate(
                pixel_weight.detach().unsqueeze(1), size=(h_f, w_f), mode='bilinear', align_corners=False
            ).squeeze(1)
            weights_flat = pw_ds[ambig_mask]
        else:
            weights_flat = None

        n_pts = feats_flat.shape[0]
        if n_pts > self.max_samples_per_batch:
            idx = torch.randperm(n_pts, device=feat_u.device)[: self.max_samples_per_batch]
            feats_flat = feats_flat[idx]
            targets_soft = targets_soft[idx]
            if weights_flat is not None:
                weights_flat = weights_flat[idx]

        # Cosine similarity against clean GT prototypes [2, D]
        proto = self.prototypes.detach()  # [2, D]
        sim_logits = torch.matmul(feats_flat, proto.t()) / self.temperature  # [M, 2]
        log_probs = F.log_softmax(sim_logits, dim=1)
        per_pixel_loss = -(targets_soft * log_probs).sum(dim=1)  # Soft cross-entropy

        if weights_flat is not None:
            return (per_pixel_loss * weights_flat).sum() / weights_flat.sum().clamp(min=1.0)
        return per_pixel_loss.mean()
