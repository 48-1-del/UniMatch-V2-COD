"""Chapter 4 Semi-Supervised COD Modules (v3) built on UniMatch-V2 (TPAMI 2025).

Three modular, independently ablatable components calibrated for DINOv2 foundation
backbones and Camouflaged Object Detection (COD):

1. CODDualStructureLoss (Module 1: COD Boundary- & Region-Aware Dual Supervision):
   - Labeled branch: Balanced boundary-weighted CE + foreground weighted Soft IoU.
   - Unlabeled branch: Pre-CutMix teacher boundary weighting (computed BEFORE CutMix
     so artificial CutMix borders are never emphasized) + guarded per-image masked
     Soft Dice (only on images with >=32 confident foreground pixels), balancing
     labeled/unlabeled gradient magnitudes and preventing low-label overfitting.

2. FlipEquivariantPurifier & AgreementThresholding (Module 2):
   - In-distribution lossless horizontal-flip dual-view EMA teacher ensemble
     (zero interpolation blur, zero upright-semantic distortion).
   - Purity-preserving agreement gating: keeps strict 0.95 confidence on background
     to prevent false positives, while rescuing 0.90~0.95 camouflaged foreground pixels
     only when both original and flipped views strongly agree (|p1 - p2| <= 0.10).

3. ComplementaryMutualConsistency (Module 3):
   - Exploits UniMatch-V2's complementary channel-dropout streams (M vs 1-M) by
     enforcing symmetric Jensen-Shannon consistency on non-CutMix uncertain pixels
     (~valid_orig & box1==0 & box2==0). Regularizes ambiguous camouflaged contours
     without trusting noisy low-confidence pseudo-labels and adds zero extra params.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CODStructureLoss(nn.Module):
    """Balanced boundary-weighted Cross-Entropy + Foreground Weighted Soft IoU for labeled GT."""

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


def compute_pre_cutmix_boundary_weight(
    probs_u_w: torch.Tensor, boundary_weight: float = 1.0
) -> torch.Tensor:
    """Compute boundary emphasis map from clean teacher probabilities BEFORE CutMix.

    Returns tensor of shape [B, H, W] >= 1.0 so artificial CutMix seams are never
    treated as object edges.
    """
    if boundary_weight <= 0.0:
        return torch.ones(
            (probs_u_w.shape[0], probs_u_w.shape[2], probs_u_w.shape[3]),
            dtype=probs_u_w.dtype,
            device=probs_u_w.device,
        )
    fg_prob = probs_u_w[:, 1:2].detach()
    edge = torch.abs(
        F.avg_pool2d(fg_prob, kernel_size=31, stride=1, padding=15) - fg_prob
    )
    return (1.0 + boundary_weight * edge).squeeze(1)


def compute_guarded_masked_dice(
    pred_u: torch.Tensor,
    target_hard: torch.Tensor,
    valid_mask: torch.Tensor,
    min_fg_pixels: int = 32,
) -> torch.Tensor:
    """Per-image Soft Dice over confident pixels, guarded against empty-foreground collapse."""
    prob_fg = torch.softmax(pred_u, dim=1)[:, 1]
    losses = []
    for idx in range(pred_u.shape[0]):
        vm = valid_mask[idx]
        fg_t = vm & (target_hard[idx] == 1)
        if int(fg_t.sum().item()) < min_fg_pixels:
            continue
        vf = vm.float()
        p = prob_fg[idx] * vf
        t = fg_t.float()
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        losses.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))

    if not losses:
        return pred_u.sum() * 0.0
    return torch.stack(losses).mean()


class FlipEquivariantPurifier:
    """Module 2a: Lossless Horizontal-Flip Dual-View EMA Teacher Purifier.

    Preserves DINOv2's upright semantic prior and exact 1:1 pixel resolution (no
    downsampling blur, no out-of-distribution 90/180/270 rotations).

    Outputs:
    - probs_ens: [B, 2, H, W] ensemble pseudo-probabilities
    - probs_orig: [B, 2, H, W] original view probabilities
    - probs_flip: [B, 2, H, W] aligned flipped view probabilities
    - pixel_weight: [B, H, W] pixel-wise agreement weight in (0, 1]
    """

    def __init__(self, pixel_gamma: float = 1.0):
        self.pixel_gamma = pixel_gamma

    @torch.no_grad()
    def __call__(self, teacher_model: nn.Module, img_u_w: torch.Tensor):
        logits_orig = teacher_model(img_u_w)
        if isinstance(logits_orig, (tuple, list)):
            logits_orig = logits_orig[0]
        probs_orig = torch.softmax(logits_orig, dim=1)

        img_flip = torch.flip(img_u_w, dims=(-1,))
        logits_flip = teacher_model(img_flip)
        if isinstance(logits_flip, (tuple, list)):
            logits_flip = logits_flip[0]
        probs_flip = torch.flip(torch.softmax(logits_flip, dim=1), dims=(-1,))

        probs_ens = 0.5 * (probs_orig + probs_flip)
        diff_fg = torch.abs(probs_orig[:, 1] - probs_flip[:, 1])
        pixel_weight = torch.exp(-self.pixel_gamma * diff_fg)

        return probs_ens, probs_orig, probs_flip, pixel_weight


class AgreementThresholding:
    """Module 2b: Purity-Preserving Foreground Agreement Gating.

    Background pixels always require strict `bg_thresh` (default 0.95) to avoid
    false positives. Foreground pixels pass if `conf_ens >= bg_thresh` OR if both
    original and flipped teacher views independently exceed `fg_agree_thresh`
    (e.g. 0.90) with view disagreement <= `fg_agree_diff` (e.g. 0.10).
    """

    def __init__(
        self,
        bg_thresh: float = 0.95,
        fg_agree_thresh: float = 0.90,
        fg_agree_diff: float = 0.10,
    ):
        self.bg_thresh = bg_thresh
        self.fg_agree_thresh = fg_agree_thresh
        self.fg_agree_diff = fg_agree_diff

    @torch.no_grad()
    def build_valid_mask(
        self,
        probs_ens: torch.Tensor,
        ignore_mask: torch.Tensor,
        probs_orig: torch.Tensor = None,
        probs_flip: torch.Tensor = None,
    ) -> torch.Tensor:
        conf_ens, mask_ens = probs_ens.max(dim=1)
        high_conf = conf_ens >= self.bg_thresh

        if probs_orig is not None and probs_flip is not None:
            p1_fg = probs_orig[:, 1]
            p2_fg = probs_flip[:, 1]
            agree_fg = (
                (mask_ens == 1)
                & (p1_fg >= self.fg_agree_thresh)
                & (p2_fg >= self.fg_agree_thresh)
                & (torch.abs(p1_fg - p2_fg) <= self.fg_agree_diff)
            )
            keep = high_conf | agree_fg
        else:
            keep = high_conf | ((mask_ens == 1) & (conf_ens >= self.fg_agree_thresh))

        return keep & (ignore_mask != 255)


class ComplementaryMutualConsistency(nn.Module):
    """Module 3 (Option B): Teacher-Anchored Asymmetric Complementary Consistency.

    Exploits UniMatch-V2's complementary channel-dropout streams (masks M and 1-M)
    on pixels where the two strong views share the exact same underlying image
    (`cutmix_box1 == 0 & cutmix_box2 == 0`) AND the EMA teacher is uncertain
    (`~valid_orig`). Unlike naive symmetric JS (which pulls an intact branch down
    toward background on small camouflaged targets and explodes late in training when
    divided by shrinking `n_pix`), this variant:
    1. Elects the more confident branch as peer teacher only when it reaches
       `conf >= peer_conf_thresh` AND agrees with the clean EMA teacher (`mask_w`);
    2. Supervises strictly one-way (`stop_grad` on winner) weighted by confidence;
    3. Normalizes by total valid image pixels (`ignore_mask != 255`), matching `loss_u`.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        min_uncertain_pixels: int = 16,
        peer_conf_thresh: float = 0.75,
    ):
        super().__init__()
        self.eps = eps
        self.min_uncertain_pixels = min_uncertain_pixels
        self.peer_conf_thresh = peer_conf_thresh

    def forward(
        self,
        pred_u_s1: torch.Tensor,
        pred_u_s2: torch.Tensor,
        cutmix_box1: torch.Tensor,
        cutmix_box2: torch.Tensor,
        valid_orig: torch.Tensor,
        ignore_mask: torch.Tensor,
        probs_u_w: torch.Tensor = None,
    ) -> torch.Tensor:
        valid_region = ignore_mask != 255
        uncertain_mask = (
            valid_region
            & (cutmix_box1 == 0)
            & (cutmix_box2 == 0)
            & (~valid_orig)
        )

        with torch.no_grad():
            p1_ng = torch.softmax(pred_u_s1.float(), dim=1).clamp(min=self.eps, max=1.0 - self.eps)
            p2_ng = torch.softmax(pred_u_s2.float(), dim=1).clamp(min=self.eps, max=1.0 - self.eps)
            conf1, arg1 = p1_ng.max(dim=1)
            conf2, arg2 = p2_ng.max(dim=1)

            if probs_u_w is not None:
                mask_w = probs_u_w.detach().argmax(dim=1)
                agree1 = arg1 == mask_w
                agree2 = arg2 == mask_w
            else:
                agree1 = torch.ones_like(arg1, dtype=torch.bool)
                agree2 = torch.ones_like(arg2, dtype=torch.bool)

            m12 = uncertain_mask & (conf1 >= conf2) & (conf1 >= self.peer_conf_thresh) & agree1
            m21 = uncertain_mask & (conf2 > conf1) & (conf2 >= self.peer_conf_thresh) & agree2

            w12 = ((conf1 - 0.5) * 2.0).clamp(0.0, 1.0) * m12.float()
            w21 = ((conf2 - 0.5) * 2.0).clamp(0.0, 1.0) * m21.float()

        active_pixels = int((m12 | m21).sum().item())
        if active_pixels < self.min_uncertain_pixels:
            return pred_u_s1.sum() * 0.0 + pred_u_s2.sum() * 0.0

        log_p1 = F.log_softmax(pred_u_s1.float(), dim=1)
        log_p2 = F.log_softmax(pred_u_s2.float(), dim=1)
        kl_12 = (p1_ng * (torch.log(p1_ng) - log_p2)).sum(dim=1)
        kl_21 = (p2_ng * (torch.log(p2_ng) - log_p1)).sum(dim=1)

        denom = valid_region.float().sum().clamp(min=1.0)
        return (kl_12 * w12 + kl_21 * w21).sum() / denom
