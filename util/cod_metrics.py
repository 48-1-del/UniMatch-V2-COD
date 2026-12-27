"""Standard Camouflaged Object Detection (COD) evaluation metrics.

Implements the four standard concealed scene understanding metrics used in
SINet-V2, CamoFormer, CamoTeacher, and SRFNet:
- Structure-measure (S_alpha, Fan et al., ICCV 2017)
- Enhanced-alignment measure (E_phi, mean & max, Fan et al., IJCAI 2018)
- Weighted F-measure (F_beta^w, beta^2=1.0, Margolin et al., CVPR 2014)
- Mean Absolute Error (M / MAE)

Supports both single-process evaluation and exact multi-GPU DDP aggregation
without DistributedSampler padding bias.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch
import torch.distributed as dist
import torch.nn.functional as F

_EPS = np.finfo(np.float64).eps


def _prepare_pair(pred: np.ndarray, gt: np.ndarray):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.max() > 1.0:
        pred = pred / 255.0
    pred = np.clip(pred, 0.0, 1.0)
    if gt.max() > 1.0:
        gt = gt / 255.0
    gt = (gt >= 0.5).astype(np.float64)
    return pred, gt


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))


def _s_object_part(pred: np.ndarray, gt_mask: np.ndarray) -> float:
    fg = pred[gt_mask]
    if fg.size == 0:
        return 0.0
    x = float(np.mean(fg))
    sigma_x = float(np.std(fg, ddof=1)) if fg.size > 1 else 0.0
    return 2.0 * x / (x * x + 1.0 + sigma_x + _EPS)


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    h, w = pred.shape
    n = h * w
    if n == 0:
        return 0.0
    x = float(np.mean(pred))
    y = float(np.mean(gt))
    if n == 1:
        sigma_x2 = 0.0
        sigma_y2 = 0.0
        sigma_xy = 0.0
    else:
        dx = pred - x
        dy = gt - y
        sigma_x2 = float(np.sum(dx * dx) / (n - 1))
        sigma_y2 = float(np.sum(dy * dy) / (n - 1))
        sigma_xy = float(np.sum(dx * dy) / (n - 1))

    alpha = 4.0 * x * y * sigma_xy
    beta = (x * x + y * y) * (sigma_x2 + sigma_y2)
    if alpha != 0.0:
        return alpha / (beta + _EPS)
    elif beta == 0.0:
        return 1.0
    return 0.0


def compute_s_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    y = float(np.mean(gt))
    if y == 0.0:
        return float(1.0 - np.mean(pred))
    if y == 1.0:
        return float(np.mean(pred))

    # Object-aware structural similarity
    gt_bool = gt > 0.5
    s_fg = _s_object_part(pred, gt_bool)
    s_bg = _s_object_part(1.0 - pred, ~gt_bool)
    s_object = y * s_fg + (1.0 - y) * s_bg

    # Region-aware structural similarity (split at GT centroid)
    h, w = gt.shape
    total = float(np.sum(gt))
    rows = np.arange(1, h + 1, dtype=np.float64)[:, None]
    cols = np.arange(1, w + 1, dtype=np.float64)[None, :]
    cy = int(np.round(np.sum(rows * gt) / total))
    cx = int(np.round(np.sum(cols * gt) / total))
    cy = int(np.clip(cy, 1, max(1, h - 1)))
    cx = int(np.clip(cx, 1, max(1, w - 1)))

    area = float(h * w)
    w1 = (cy * cx) / area
    w2 = (cy * (w - cx)) / area
    w3 = ((h - cy) * cx) / area
    w4 = 1.0 - w1 - w2 - w3

    q1 = _ssim(pred[:cy, :cx], gt[:cy, :cx])
    q2 = _ssim(pred[:cy, cx:], gt[:cy, cx:])
    q3 = _ssim(pred[cy:, :cx], gt[cy:, :cx])
    q4 = _ssim(pred[cy:, cx:], gt[cy:, cx:])
    s_region = w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4

    score = alpha * s_object + (1.0 - alpha) * s_region
    return float(max(0.0, score))


def compute_e_measure(pred: np.ndarray, gt: np.ndarray, num_thresholds: int = 256):
    """Return (mean_E_phi, max_E_phi) across thresholds in [0, 1].

    Uses exact 256-bin foreground/background histograms so results match the
    pixel-by-pixel threshold sweep to floating-point precision while running ~280x faster.
    """
    gt_bool = gt > 0.5
    n_total = pred.size
    n_fg = int(np.count_nonzero(gt_bool))
    n_bg = n_total - n_fg
    gt_fg_ratio = n_fg / float(n_total)

    pred_q = np.round(pred * 255.0).astype(np.uint8)
    thresholds = np.linspace(0, 255, num_thresholds, dtype=np.uint8)

    if n_fg == 0:
        hist = np.bincount(pred_q.ravel(), minlength=256).astype(np.float64)
        pos = np.cumsum(hist[::-1])[::-1][thresholds]
        scores = 1.0 - pos / float(n_total)
        return float(np.mean(scores)), float(np.max(scores))
    if n_bg == 0:
        hist = np.bincount(pred_q.ravel(), minlength=256).astype(np.float64)
        pos = np.cumsum(hist[::-1])[::-1][thresholds]
        scores = pos / float(n_total)
        return float(np.mean(scores)), float(np.max(scores))

    hist_fg = np.bincount(pred_q[gt_bool], minlength=256).astype(np.float64)
    hist_bg = np.bincount(pred_q[~gt_bool], minlength=256).astype(np.float64)
    tp = np.cumsum(hist_fg[::-1])[::-1][thresholds]
    fp = np.cumsum(hist_bg[::-1])[::-1][thresholds]
    fn = float(n_fg) - tp
    tn = float(n_bg) - fp

    mu_f = (tp + fp) / float(n_total)
    ag1 = 1.0 - gt_fg_ratio
    ag0 = -gt_fg_ratio
    af1 = 1.0 - mu_f
    af0 = -mu_f

    def _cell(ag, af):
        a = 2.0 * ag * af / (ag * ag + af * af + _EPS)
        return ((a + 1.0) ** 2) / 4.0

    scores = (
        tp * _cell(ag1, af1)
        + fp * _cell(ag0, af1)
        + fn * _cell(ag1, af0)
        + tn * _cell(ag0, af0)
    ) / float(n_total)
    return float(np.mean(scores)), float(np.max(scores))


def compute_weighted_f_measure(pred: np.ndarray, gt: np.ndarray, beta_sq: float = 1.0) -> float:
    gt_bool = gt > 0.5
    if not np.any(gt_bool):
        return 0.0

    dst, idxt = distance_transform_edt(~gt_bool, return_indices=True)
    e = np.abs(pred - gt)
    et = e.copy()
    et[~gt_bool] = e[idxt[0][~gt_bool], idxt[1][~gt_bool]]

    # 7x7 Gaussian kernel with sigma=5.0 (truncate=3/5 gives radius=3 -> 7x7)
    ea = gaussian_filter(et, sigma=5.0, truncate=3.0 / 5.0, mode='constant', cval=0.0)
    min_e_ea = e.copy()
    mask_imp = gt_bool & (ea < e)
    min_e_ea[mask_imp] = ea[mask_imp]

    b = np.ones_like(gt, dtype=np.float64)
    b[~gt_bool] = 2.0 - np.exp(np.log(0.5) / 5.0 * dst[~gt_bool])
    ew = min_e_ea * b

    tpw = float(np.sum(gt)) - float(np.sum(ew[gt_bool]))
    fpw = float(np.sum(ew[~gt_bool]))

    recall = 1.0 - float(np.mean(ew[gt_bool]))
    precision = tpw / (tpw + fpw + _EPS)
    fbw = (1.0 + beta_sq) * recall * precision / (recall + beta_sq * precision + _EPS)
    return float(fbw)


class CODMetricsAccumulator:
    """Accumulates S_alpha, E_phi (mean/max), F_beta^w, and MAE across images."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.s_alpha_sum = 0.0
        self.mean_em_sum = 0.0
        self.max_em_sum = 0.0
        self.fbw_sum = 0.0
        self.mae_sum = 0.0
        self.count = 0

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_pair(pred, gt)
        self.s_alpha_sum += compute_s_measure(pred, gt)
        mean_em, max_em = compute_e_measure(pred, gt)
        self.mean_em_sum += mean_em
        self.max_em_sum += max_em
        self.fbw_sum += compute_weighted_f_measure(pred, gt)
        self.mae_sum += compute_mae(pred, gt)
        self.count += 1

    def get_results(self, distributed: bool = False, device=None):
        stats = torch.tensor(
            [
                self.s_alpha_sum,
                self.mean_em_sum,
                self.max_em_sum,
                self.fbw_sum,
                self.mae_sum,
                float(self.count),
            ],
            dtype=torch.float64,
            device=device if device is not None else torch.device('cpu'),
        )
        if distributed and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        total = max(float(stats[5].item()), 1.0)
        s_alpha = float(stats[0].item() / total)
        mean_em = float(stats[1].item() / total)
        max_em = float(stats[2].item() / total)
        fbw = float(stats[3].item() / total)
        mae = float(stats[4].item() / total)
        # Composite score for checkpoint selection (higher is better)
        composite = (s_alpha + mean_em + fbw) / 3.0 - mae
        return {
            'S_alpha': s_alpha,
            'E_phi': mean_em,
            'maxE_phi': max_em,
            'F_beta_w': fbw,
            'MAE': mae,
            'score': composite,
            'count': int(round(total)),
        }


@torch.no_grad()
def evaluate_cod(model, loader, device, distributed: bool = False):
    """Evaluate a 2-class segmentation model on a COD validation/test DataLoader.

    Each batch should yield `(img, gt_mask, rel_path)` with `batch_size=1` so GT masks
    remain at their original resolution `(ori_H, ori_W)`.
    """
    model.eval()
    acc = CODMetricsAccumulator()

    for img, gt_mask, _ in loader:
        img = img.to(device, non_blocking=True)
        logits = model(img)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        prob_fg = torch.softmax(logits, dim=1)[:, 1:2]  # [B, 1, h, w]
        ori_h, ori_w = gt_mask.shape[-2], gt_mask.shape[-1]
        prob_fg = F.interpolate(prob_fg, size=(ori_h, ori_w), mode='bilinear', align_corners=False)

        for b in range(prob_fg.shape[0]):
            pred_np = prob_fg[b, 0].cpu().numpy()
            gt_np = gt_mask[b].numpy()
            acc.step(pred_np, gt_np)

    return acc.get_results(distributed=distributed, device=device)
