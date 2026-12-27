#!/usr/bin/env python3
"""Efficiency Benchmark (Params / FLOPs / FPS / VRAM) & Mechanism Heatmap Visualizer for Chapter 4.

Supports two thesis-ready modes with zero extra third-party dependencies (pure PyTorch + NumPy + PIL):

1. `--benchmark`:
   Measures Total/Decoder Params (M), GFLOPs, single-image inference FPS, and Peak VRAM (MB)
   across the ablation ladder (Vanilla DPT -> +ASDC -> +ASDC+SGAFF -> Full Route B).

2. `--vis-heatmap`:
   Generates a side-by-side figure containing:
     Input | GT (if provided) | Baseline Pred (if --vanilla-ckpt) | Ours Pred | SGAFF Semantic Gate | AFF Fusion Weight
"""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from dataset.transform import normalize
from model.semseg.dpt import DPT
from model.util.cod_blocks import SGAFFFusionBlock
from util.utils import count_params


MODEL_CONFIGS = {
    'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def _strip_module(state_dict):
    return {
        (k[len('module.'):] if k.startswith('module.') else k): v
        for k, v in state_dict.items()
    }


def _load_ckpt_model(cfg, ckpt_path, use_ema=True, device=torch.device('cpu')):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if use_ema and isinstance(ckpt, dict) and 'model_ema' in ckpt:
        state = ckpt['model_ema']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
    else:
        state = ckpt
    clean_state = _strip_module(state)

    arch_cfg = ckpt.get('arch_cfg', {}) if isinstance(ckpt, dict) else {}
    if arch_cfg:
        use_asdc = bool(arch_cfg.get('use_asdc', False))
        use_sgaff = bool(arch_cfg.get('use_sgaff', False))
        use_freq_lka = bool(arch_cfg.get('use_freq_lka', False))
        use_dysample = bool(arch_cfg.get('use_dysample', False))
    else:
        use_asdc = any('asdc3.' in k or 'asdc4.' in k for k in clean_state)
        use_sgaff = any('gate_psi.' in k or 'local_att.' in k for k in clean_state)
        use_freq_lka = (not use_sgaff) and any('alpf_gen.' in k or 'lka_proj.' in k for k in clean_state)
        use_dysample = any('upsample_head.' in k for k in clean_state)
    proj_dim = cfg.get('proj_dim', 64) if any('proj_head.' in k for k in clean_state) else 0

    size_key = cfg['backbone'].split('_')[-1]
    model = DPT(
        **MODEL_CONFIGS[size_key],
        nclass=cfg['nclass'],
        proj_dim=proj_dim,
        use_asdc=use_asdc,
        use_freq_lka=use_freq_lka,
        use_sgaff=use_sgaff,
        use_dysample=use_dysample,
    )
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'State dict mismatch for {ckpt_path}: missing={missing[:5]}, unexpected={unexpected[:5]}'
        )
    model.to(device).eval()
    return model, {
        'use_asdc': use_asdc,
        'use_sgaff': use_sgaff,
        'use_freq_lka': use_freq_lka,
        'use_dysample': use_dysample,
    }


def _estimate_gflops_fallback(model, x):
    """Lightweight hook-based MACs*2 GFLOPs fallback when FlopCounterMode is unavailable."""
    flops = [0]
    hooks = []

    def _conv_hook(mod, inp, out):
        if not isinstance(out, torch.Tensor):
            return
        b, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        c_in = mod.in_channels // mod.groups
        flops[0] += 2 * b * c_out * h_out * w_out * c_in * kh * kw

    def _linear_hook(mod, inp, out):
        if not isinstance(out, torch.Tensor):
            return
        elements = out.numel() // mod.out_features
        flops[0] += 2 * elements * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))

    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return flops[0] / 1e9


def measure_gflops(model, x):
    """Compute exact forward GFLOPs via PyTorch FlopCounterMode (with clean fallback)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(model, display=False) as fc:
            model(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return _estimate_gflops_fallback(model, x)


@torch.no_grad()
def run_benchmark(cfg, device, img_size, warmup=5, iters=20):
    size_key = cfg['backbone'].split('_')[-1]
    variants = [
        ('Vanilla UniMatch-V2', False, False, False),
        ('+ ASDC (4.2.1)', True, False, False),
        ('+ ASDC + SGAFF (4.2.1 + 4.2.2a)', True, True, False),
        ('Full Route B (ASDC + SGAFF + DySample)', True, True, True),
    ]

    x = torch.randn(1, 3, img_size, img_size, device=device)
    rows = []
    for name, u_asdc, u_sgaff, u_dy in variants:
        model = DPT(
            **MODEL_CONFIGS[size_key],
            nclass=cfg['nclass'],
            use_asdc=u_asdc,
            use_sgaff=u_sgaff,
            use_dysample=u_dy,
        ).to(device).eval()

        total_m = count_params(model)
        dec_m = count_params(model.head)
        gflops = measure_gflops(model, x)

        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for _ in range(warmup):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / max(iters, 1)
        fps = 1.0 / max(dt, 1e-6)
        vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            if device.type == 'cuda' else 0.0
        )

        rows.append((name, total_m, dec_m, gflops, fps, vram_mb))
        del model

    print(f'\n=== Efficiency Summary ({cfg["backbone"]}, {img_size}x{img_size}, {device}) ===')
    print('| Method | Total Params (M) | Decoder Params (M) | GFLOPs | FPS | Peak VRAM (MB) |')
    print('| :--- | :---: | :---: | :---: | :---: | :---: |')
    for name, tm, dm, gf, fps, vram in rows:
        v_str = f'{vram:.1f}' if device.type == 'cuda' else '-'
        print(f'| {name} | {tm:.2f} | {dm:.2f} | {gf:.2f} | {fps:.1f} | {v_str} |')

    print('\n=== LaTeX Rows ===')
    for name, tm, dm, gf, fps, vram in rows:
        v_str = f'{vram:.1f}' if device.type == 'cuda' else '-'
        print(f'{name} & {tm:.2f} & {dm:.2f} & {gf:.2f} & {fps:.1f} & {v_str} \\\\')


def _apply_jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Convert `[H, W]` float array in [0, 1] into smooth RGB uint8 Jet/Heatmap."""
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.round(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _normalize_map(t: torch.Tensor, target_hw):
    up = F.interpolate(t, size=target_hw, mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    lo, hi = float(up.min()), float(up.max())
    if hi - lo > 1e-6:
        return (up - lo) / (hi - lo)
    return np.clip(up, 0.0, 1.0)


@torch.no_grad()
def run_vis_heatmap(cfg, args, device):
    eval_size = args.eval_size or cfg.get('eval_size', cfg['crop_size'])
    img_pil = Image.open(args.image).convert('RGB')
    ori_w, ori_h = img_pil.size
    img_resized = img_pil.resize((eval_size, eval_size), Image.BILINEAR)
    img_t = normalize(img_resized).unsqueeze(0).to(device)

    model, arch = _load_ckpt_model(cfg, args.checkpoint, use_ema=args.use_ema, device=device)
    for mod in model.head.modules():
        if isinstance(mod, SGAFFFusionBlock) and mod.has_skip:
            mod.capture_maps = True

    logits = model(img_t)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    prob_up = F.interpolate(prob, size=(ori_h, ori_w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()

    panels = [('Input', np.asarray(img_pil, dtype=np.uint8))]

    if args.gt:
        gt_arr = (np.asarray(Image.open(args.gt).convert('L')) > 128).astype(np.uint8) * 255
        gt_rgb = np.stack([gt_arr, gt_arr, gt_arr], axis=-1)
        panels.append(('GT', gt_rgb))

    if args.vanilla_ckpt:
        m_van, _ = _load_ckpt_model(cfg, args.vanilla_ckpt, use_ema=args.use_ema, device=device)
        v_logits = m_van(img_t)
        if isinstance(v_logits, (tuple, list)):
            v_logits = v_logits[0]
        v_prob = torch.softmax(v_logits, dim=1)[:, 1:2]
        v_up = F.interpolate(v_prob, size=(ori_h, ori_w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        v_gray = np.round(np.clip(v_up, 0.0, 1.0) * 255.0).astype(np.uint8)
        panels.append(('Baseline', np.stack([v_gray, v_gray, v_gray], axis=-1)))

    p_gray = np.round(np.clip(prob_up, 0.0, 1.0) * 255.0).astype(np.uint8)
    panels.append(('Ours Pred', np.stack([p_gray, p_gray, p_gray], axis=-1)))

    base_rgb = np.asarray(img_pil, dtype=np.float32)
    ref1 = model.head.scratch.refinenet1
    if isinstance(ref1, SGAFFFusionBlock) and ref1.last_gate is not None:
        gate_norm = _normalize_map(ref1.last_gate, (ori_h, ori_w))
        gate_blend = np.clip(0.45 * base_rgb + 0.55 * _apply_jet_colormap(gate_norm), 0, 255).astype(np.uint8)
        panels.append(('Spatial Gate', gate_blend))
    if isinstance(ref1, SGAFFFusionBlock) and ref1.last_aff is not None:
        aff_norm = _normalize_map(ref1.last_aff, (ori_h, ori_w))
        aff_blend = np.clip(0.45 * base_rgb + 0.55 * _apply_jet_colormap(aff_norm), 0, 255).astype(np.uint8)
        panels.append(('MS-CAM Weight', aff_blend))

    pad = 8
    header = 24
    panel_w = ori_w
    canvas_w = len(panels) * panel_w + (len(panels) + 1) * pad
    canvas_h = ori_h + header + pad * 2
    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, arr) in enumerate(panels):
        x0 = pad + idx * (panel_w + pad)
        draw.text((x0 + 4, 4), title, fill=(0, 0, 0))
        canvas.paste(Image.fromarray(arr).resize((ori_w, ori_h), Image.BILINEAR), (x0, header + pad))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f'[INFO] Saved mechanism visualization ({arch}) -> {out_path}')


def main():
    parser = argparse.ArgumentParser(description='COD Model Efficiency & Mechanism Visualization Tool')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--benchmark', action='store_true', help='Benchmark Params / GFLOPs / FPS / Peak VRAM')
    parser.add_argument('--vis-heatmap', action='store_true', help='Export prediction & SGAFF gate heatmaps')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path for --vis-heatmap')
    parser.add_argument('--vanilla-ckpt', type=str, default=None, help='Optional baseline checkpoint for side-by-side vis')
    parser.add_argument('--use-ema', action='store_true', help='Load model_ema weights')
    parser.add_argument('--image', type=str, default=None, help='Input RGB image path for --vis-heatmap')
    parser.add_argument('--gt', type=str, default=None, help='Optional GT mask path for --vis-heatmap')
    parser.add_argument('--out', type=str, default='vis_preds/mechanism_vis.png', help='Output PNG path')
    parser.add_argument('--eval-size', type=int, default=None)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, 'r', encoding='utf-8'))
    device = torch.device(args.device)
    eval_size = args.eval_size or cfg.get('eval_size', cfg['crop_size'])

    if not args.benchmark and not args.vis_heatmap:
        args.benchmark = True

    if args.benchmark:
        run_benchmark(cfg, device, eval_size, warmup=args.warmup, iters=args.iters)

    if args.vis_heatmap:
        if not args.checkpoint or not args.image:
            raise ValueError('--vis-heatmap requires both --checkpoint and --image')
        run_vis_heatmap(cfg, args, device)


if __name__ == '__main__':
    main()
