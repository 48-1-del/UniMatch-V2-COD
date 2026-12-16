"""Chapter 4 Semi-Supervised COD Modules (v2) built on UniMatch-V2 (TPAMI 2025).

Three modular, independently ablatable non-COD-inspired components specifically
calibrated for DINOv2 foundation backbones and Camouflaged Object Detection:

1. DecoupledDynamicThreshold (FreeMatch-inspired, DINOv2-calibrated):
   Maintains class-specific EMA thresholds with high purity bounds
   (bg in [0.93, 0.96], fg in [0.86, 0.94]) so camouflaged foreground recall
   improves without admitting noisy false positives, plus an ambiguous-band mask
   for gentle soft-label consistency on uncertain boundary pixels.

2. MultiViewConsistencyPurifier (In-distribution Flip + Multi-Scale Consistency):
   Replaces out-of-distribution 90/180/270-degree rotations with in-distribution
   horizontal-flip + multi-scale (0.85x, patch-14 aligned) dual-view consistency
   on the EMA teacher, preserving DINOv2's upright semantic prior while producing
   denoised ensemble pseudo-labels and relative pixel/instance reliability weights.
   (Also supports legacy mode='rot90' via config for ablation comparisons.)

3. LocalPrototypeContrastiveLoss (Per-Image Local Foreground-Background Contrast):
   Instead of collapsing all diverse camouflaged species/humans into one global
   prototype vector, builds per-image local foreground and background prototypes
   from high-confidence core regions and regularizes each image's ambiguous
   boundary embeddings against its own surrounding background (zero inference cost).

Also provides a balanced CODStructureLoss (wbce + iou_weight * wiou) for labeled GT.
"""

import random
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class CODStructureLoss(nn.Module):
    """Balanced boundary-weighted Cross-Entropy + Foreground Weighted Soft IoU.

    Intended strictly for labeled ground-truth masks. Default weights
    (boundary_weight=2.0, iou_weight=0.3) enhance F_beta^w and E_phi without
    over-sharpening probabilities (preserving S_alpha) or overwhelming loss_u.
    """

    def __init__(
        self,
        ignore_index: int = 255,
        boundary_weight: float = 2.0,
        iou_weight: float = 0.3,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.boundary_weight = boundary_weight
        self.iou_weight = iou_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        target_clean = target.clone()
        target_clean[~valid] = 0
        target_f = target_clean.float().unsqueeze(1)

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

        return wbce + self.iou_weight * wiou


class DecoupledDynamicThreshold:
    """Module 1: DINOv2-Calibrated Foreground-Background Decoupled Thresholding.

    Keeps background filtering near UniMatch-V2's optimal 0.95 ([0.93, 0.96])
    and sets a high-purity adaptive foreground threshold ([0.86, 0.94]) to lift
    camouflaged recall without letting low-confidence false positives flood training.
    """

    def __init__(
        self,
        momentum: float = 0.99,
        bg_init: float = 0.95,
        fg_init: float = 0.90,
        bg_bounds=(0.93, 0.96),
        fg_bounds=(0.86, 0.94),
        fg_scale: float = 0.97,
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
            self.tau_bg = m * self.tau_bg + (1.0 - m) * (bg_sum / bg_cnt)
        if fg_cnt > 10.0:
            self.tau_fg = m * self.tau_fg + (1.0 - m) * (fg_sum / fg_cnt)

        self.step_count += 1

    def get_thresholds(self):
        bg_th = min(max(self.tau_bg, self.bg_bounds[0]), self.bg_bounds[1])
        fg_raw = self.tau_fg * self.fg_scale
        fg_th = min(max(fg_raw, self.fg_bounds[0]), self.fg_bounds[1])
        if self.warmup_iters > 0 and self.step_count < self.warmup_iters:
            alpha = self.step_count / float(self.warmup_iters)
            fg_th = self.fg_bounds[1] - alpha * (self.fg_bounds[1] - fg_th)
        return bg_th, fg_th

    def build_valid_mask(
        self, conf: torch.Tensor, mask: torch.Tensor, ignore_mask: torch.Tensor
    ) -> torch.Tensor:
        bg_th, fg_th = self.get_thresholds()
        keep_bg = (mask == 0) & (conf >= bg_th)
        keep_fg = (mask == 1) & (conf >= fg_th)
        return (keep_bg | keep_fg) & (ignore_mask != 255)

    def build_soft_mask(
        self,
        conf: torch.Tensor,
        mask: torch.Tensor,
        ignore_mask: torch.Tensor,
        soft_low: float = 0.60,
    ) -> torch.Tensor:
        """Select medium-confidence uncertain pixels for gentle soft-label consistency."""
        hard_valid = self.build_valid_mask(conf, mask, ignore_mask)
        return (~hard_valid) & (conf >= soft_low) & (ignore_mask != 255)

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


class MultiViewConsistencyPurifier:
    """Module 2: In-Distribution Multi-View Consistency Pseudo-Label Purifier.

    Supports:
    - mode='flip_scale' (default, recommended): horizontal flip + patch-14 aligned
      multi-scale view (e.g. 0.85x), preserving upright semantic priors of DINOv2
      while capturing multi-scale camouflaged cues without black borders.
    - mode='rot90': lossless 90/180/270-degree rotation consistency (legacy).

    Outputs:
    - probs_ens: [B, 2, H, W] ensemble pseudo-probabilities
    - pixel_weight: [B, H, W] pixel-wise consistency weight in (0, 1]
    - inst_weight: [B, 1, 1] instance-wise reliability weight in [min_inst_weight, 1.0]
    """

    def __init__(
        self,
        pixel_gamma: float = 1.5,
        min_inst_weight: float = 0.5,
        mode: str = 'flip_scale',
        aux_scale: float = 0.85,
        patch_size: int = 14,
    ):
        self.pixel_gamma = pixel_gamma
        self.min_inst_weight = min_inst_weight
        self.mode = mode
        self.aux_scale = aux_scale
        self.patch_size = patch_size

    @torch.no_grad()
    def __call__(self, teacher_model: nn.Module, img_u_w: torch.Tensor):
        h, w = img_u_w.shape[-2], img_u_w.shape[-1]

        logits_orig = teacher_model(img_u_w)
        if isinstance(logits_orig, (tuple, list)):
            logits_orig = logits_orig[0]
        probs_orig = torch.softmax(logits_orig, dim=1)

        if self.mode == 'rot90':
            k = random.choice((1, 2, 3))
            img_aux = torch.rot90(img_u_w, k=k, dims=(-2, -1))
            logits_aux = teacher_model(img_aux)
            if isinstance(logits_aux, (tuple, list)):
                logits_aux = logits_aux[0]
            probs_aux_aligned = torch.rot90(torch.softmax(logits_aux, dim=1), k=-k, dims=(-2, -1))
        else:
            # In-distribution horizontal flip + patch-14 aligned multi-scale view
            img_flip = torch.flip(img_u_w, dims=(-1,))
            ps = self.patch_size
            sh = max(ps, int(round(h * self.aux_scale / ps)) * ps)
            sw = max(ps, int(round(w * self.aux_scale / ps)) * ps)
            if sh != h or sw != w:
                img_aux = F.interpolate(img_flip, size=(sh, sw), mode='bilinear', align_corners=True)
            else:
                img_aux = img_flip

            logits_aux = teacher_model(img_aux)
            if isinstance(logits_aux, (tuple, list)):
                logits_aux = logits_aux[0]
            probs_aux = torch.softmax(logits_aux, dim=1)
            if sh != h or sw != w:
                probs_aux = F.interpolate(probs_aux, size=(h, w), mode='bilinear', align_corners=True)
            probs_aux_aligned = torch.flip(probs_aux, dims=(-1,))

        # 1. Denoised ensemble probability
        probs_ens = 0.5 * (probs_orig + probs_aux_aligned)

        # 2. Pixel-wise agreement weight
        diff_fg = torch.abs(probs_orig[:, 1] - probs_aux_aligned[:, 1])
        pixel_weight = torch.exp(-self.pixel_gamma * diff_fg)

        # 3. Instance-wise soft-Dice reliability weight
        p1 = probs_orig[:, 1]
        p2 = probs_aux_aligned[:, 1]
        inter = (p1 * p2).sum(dim=(1, 2))
        denom = p1.sum(dim=(1, 2)) + p2.sum(dim=(1, 2))
        soft_dice = (2.0 * inter + 1.0) / (denom + 1.0)
        mean_agree = (1.0 - diff_fg.mean(dim=(1, 2))).clamp(0.0, 1.0)
        inst_score = torch.where(denom > 20.0, soft_dice, mean_agree)
        inst_weight = inst_score.clamp(min=self.min_inst_weight, max=1.0).view(-1, 1, 1)

        return probs_ens, pixel_weight, inst_weight


# Backward-compatible alias
RotationConsistencyPurifier = MultiViewConsistencyPurifier


class LocalPrototypeContrastiveLoss(nn.Module):
    """Module 3: Intra-Image Local Prototype Contrastive Regularizer.

    Avoids cross-species prototype collapse (e.g. forcing humans in CAMO and insects
    in COD10K into a single global vector) by constructing per-image foreground and
    background prototypes from each image's own high-confidence core regions:
    - On labeled images: separates GT foreground vs. local surrounding background.
    - On unlabeled images: pulls each image's ambiguous boundary embeddings toward
      its own high-confidence local foreground/background prototypes.
    Zero extra parameters or latency at inference time.
    """

    def __init__(
        self,
        feat_dim: int = 64,
        temperature: float = 0.2,
        core_thresh: float = 0.90,
        ambig_low: float = 0.50,
        ambig_high: float = 0.95,
        min_core_pixels: int = 16,
        max_samples_per_image: int = 512,
        # Unused legacy kwargs accepted silently for config backward compatibility
        momentum: float = 0.99,
        max_samples_per_batch: int = 2048,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.temperature = temperature
        self.core_thresh = core_thresh
        self.ambig_low = ambig_low
        self.ambig_high = ambig_high
        self.min_core_pixels = min_core_pixels
        self.max_samples_per_image = max_samples_per_image

    def forward_labeled(self, feat_l: torch.Tensor, mask_l: torch.Tensor) -> torch.Tensor:
        """Intra-image local foreground-background prototype separation on labeled GT."""
        b, d, h_f, w_f = feat_l.shape
        feat_norm = F.normalize(feat_l, dim=1)
        mask_ds = F.interpolate(
            mask_l.unsqueeze(1).float(), size=(h_f, w_f), mode='nearest'
        ).squeeze(1).long()

        losses = []
        for idx in range(b):
            m = mask_ds[idx]
            fg_mask = m == 1
            bg_mask = m == 0
            if int(fg_mask.sum().item()) < self.min_core_pixels or int(bg_mask.sum().item()) < self.min_core_pixels:
                continue

            f_hw = feat_norm[idx].permute(1, 2, 0)  # [h_f, w_f, D]
            fg_feats = f_hw[fg_mask]
            bg_feats = f_hw[bg_mask]

            # Detached local prototypes for this specific image
            c_bg = F.normalize(bg_feats.detach().mean(dim=0), dim=0)
            c_fg = F.normalize(fg_feats.detach().mean(dim=0), dim=0)
            protos = torch.stack([c_bg, c_fg], dim=0)  # [2, D]

            # Sample balanced pixels near/inside foreground & background
            n_fg = min(fg_feats.shape[0], self.max_samples_per_image // 2)
            n_bg = min(bg_feats.shape[0], self.max_samples_per_image // 2)
            fg_idx = torch.randperm(fg_feats.shape[0], device=feat_l.device)[:n_fg]
            bg_idx = torch.randperm(bg_feats.shape[0], device=feat_l.device)[:n_bg]

            sample_f = torch.cat([bg_feats[bg_idx], fg_feats[fg_idx]], dim=0)
            sample_y = torch.cat(
                [
                    torch.zeros(n_bg, dtype=torch.long, device=feat_l.device),
                    torch.ones(n_fg, dtype=torch.long, device=feat_l.device),
                ],
                dim=0,
            )
            sim_logits = torch.matmul(sample_f, protos.t()) / self.temperature
            losses.append(F.cross_entropy(sim_logits, sample_y))

        if not losses:
            return feat_l.sum() * 0.0
        return torch.stack(losses).mean()

    def forward_unlabeled(
        self,
        feat_u: torch.Tensor,
        probs_u_teacher: torch.Tensor,
        ignore_mask: torch.Tensor,
        pixel_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """Align each unlabeled image's ambiguous boundary pixels to its own local core prototypes."""
        b, d, h_f, w_f = feat_u.shape
        feat_norm = F.normalize(feat_u, dim=1)

        probs_ds = F.interpolate(
            probs_u_teacher.detach(), size=(h_f, w_f), mode='bilinear', align_corners=False
        )
        conf_ds, pseudo_ds = probs_ds.max(dim=1)
        ignore_ds = F.interpolate(
            ignore_mask.unsqueeze(1).float(), size=(h_f, w_f), mode='nearest'
        ).squeeze(1).long()

        # Morphological boundary band around pseudo-mask
        fg_bin = (pseudo_ds == 1).float().unsqueeze(1)
        dil = F.max_pool2d(fg_bin, kernel_size=5, stride=1, padding=2)
        ero = -F.max_pool2d(-fg_bin, kernel_size=5, stride=1, padding=2)
        boundary_band = (dil - ero).squeeze(1) > 0.5

        pw_ds = None
        if pixel_weight is not None:
            pw_ds = F.interpolate(
                pixel_weight.detach().unsqueeze(1), size=(h_f, w_f), mode='bilinear', align_corners=False
            ).squeeze(1)

        losses = []
        for idx in range(b):
            valid = ignore_ds[idx] != 255
            core_bg = valid & (probs_ds[idx, 0] >= self.core_thresh)
            core_fg = valid & (probs_ds[idx, 1] >= self.core_thresh)
            if int(core_fg.sum().item()) < self.min_core_pixels or int(core_bg.sum().item()) < self.min_core_pixels:
                continue

            ambig = valid & (
                ((conf_ds[idx] >= self.ambig_low) & (conf_ds[idx] < self.ambig_high))
                | (boundary_band[idx] & (conf_ds[idx] >= self.ambig_low))
            )
            if not ambig.any():
                continue

            f_hw = feat_norm[idx].permute(1, 2, 0)  # [h_f, w_f, D]
            c_bg = F.normalize(f_hw[core_bg].detach().mean(dim=0), dim=0)
            c_fg = F.normalize(f_hw[core_fg].detach().mean(dim=0), dim=0)
            protos = torch.stack([c_bg, c_fg], dim=0)

            amb_f = f_hw[ambig]
            amb_soft = probs_ds[idx].permute(1, 2, 0)[ambig]
            amb_w = pw_ds[idx][ambig] if pw_ds is not None else None

            if amb_f.shape[0] > self.max_samples_per_image:
                sel = torch.randperm(amb_f.shape[0], device=feat_u.device)[: self.max_samples_per_image]
                amb_f = amb_f[sel]
                amb_soft = amb_soft[sel]
                if amb_w is not None:
                    amb_w = amb_w[sel]

            sim_logits = torch.matmul(amb_f, protos.t()) / self.temperature
            log_p = F.log_softmax(sim_logits, dim=1)
            per_pix = -(amb_soft * log_p).sum(dim=1)
            if amb_w is not None:
                losses.append((per_pix * amb_w).sum() / amb_w.sum().clamp(min=1.0))
            else:
                losses.append(per_pix.mean())

        if not losses:
            return feat_u.sum() * 0.0
        return torch.stack(losses).mean()

    # Keep unified forward signature compatible with v1 callers
    def forward(
        self,
        feat_u: torch.Tensor,
        probs_u_teacher: torch.Tensor,
        ignore_mask: torch.Tensor,
        pixel_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        return self.forward_unlabeled(feat_u, probs_u_teacher, ignore_mask, pixel_weight=pixel_weight)


# Backward-compatible alias
CleanPrototypeContrastiveLoss = LocalPrototypeContrastiveLoss
