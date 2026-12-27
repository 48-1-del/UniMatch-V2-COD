#!/usr/bin/env python3
"""Evaluate a trained UniMatch-V2-COD checkpoint across CAMO, COD10K, NC4K (and CHAMELEON).

Prints both a clean Markdown table and a LaTeX row ready for Chapter 4 of the thesis,
and optionally saves predicted binary/probability masks for visual comparisons.

Usage:
    python eval_cod.py \
        --config configs/cod_dinov2_small.yaml \
        --checkpoint exp/cod/unimatch_v2_cod/dinov2_small/10p/best_ema.pth \
        --use-ema \
        --save-preds vis_preds/10p
"""

import argparse
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from dataset.cod import CODSemiDataset
from model.semseg.dpt import DPT
from util.cod_metrics import CODMetricsAccumulator


MODEL_CONFIGS = {
    'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def strip_module_prefix(state_dict):
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            cleaned[k[len('module.'):]] = v
        else:
            cleaned[k] = v
    return cleaned


@torch.no_grad()
def evaluate_dataset(model, loader, device, save_dir=None, ds_name='EVAL', log_interval=200):
    model.eval()
    acc = CODMetricsAccumulator()
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    total = len(loader)
    t_start = time.perf_counter()
    for idx, (img, gt_mask, rel_paths) in enumerate(loader, start=1):
        img = img.to(device, non_blocking=True)
        logits = model(img)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        prob_fg = torch.softmax(logits, dim=1)[:, 1:2]
        ori_h, ori_w = gt_mask.shape[-2], gt_mask.shape[-1]
        prob_fg = F.interpolate(prob_fg, size=(ori_h, ori_w), mode='bilinear', align_corners=False)

        pred_np = prob_fg[0, 0].cpu().numpy()
        gt_np = gt_mask[0].numpy()
        acc.step(pred_np, gt_np)

        if save_dir is not None:
            stem = Path(rel_paths[0]).stem
            out_img = Image.fromarray(np.clip(np.round(pred_np * 255.0), 0, 255).astype(np.uint8))
            out_img.save(Path(save_dir) / f'{stem}.png')

        if log_interval > 0 and (idx % log_interval == 0) and idx < total:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            speed = idx / elapsed
            eta = (total - idx) / speed
            print(
                f'[{ds_name:8s}] progress {idx:4d}/{total:4d} ({speed:.1f} img/s, eta {eta:.0f}s)',
                flush=True,
            )

    return acc.get_results(distributed=False, device=device)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Semi-Supervised COD model on standard benchmarks')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-root', type=str, default=None, help='Override data_root in config')
    parser.add_argument('--splits-dir', type=str, default='splits/cod')
    parser.add_argument('--datasets', type=str, nargs='+', default=['CAMO', 'COD10K', 'NC4K'])
    parser.add_argument('--use-ema', action='store_true', help='Load model_ema weights from checkpoint if available')
    parser.add_argument('--eval-size', type=int, default=None, help='Override evaluation size (multiple of 14)')
    parser.add_argument('--save-preds', type=str, default=None, help='Directory to save predicted probability PNGs')
    parser.add_argument('--vanilla', action='store_true', help='Force vanilla DPT decoder (no ASDC/SGAFF/FreqLKA/DySample)')
    parser.add_argument('--no-asdc', action='store_true', help='Force disable ASDC module when building DPT')
    parser.add_argument('--no-sgaff', action='store_true', help='Force disable SGAFF fusion blocks')
    parser.add_argument('--no-freq-lka', action='store_true', help='Force disable Freq-LKA fusion blocks')
    parser.add_argument('--no-dysample', action='store_true', help='Force disable DySample upsampling head')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, 'r', encoding='utf-8'))
    data_root = args.data_root or cfg['data_root']
    eval_size = args.eval_size or cfg.get('eval_size', cfg['crop_size'])
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    if args.use_ema and 'model_ema' in ckpt:
        state = ckpt['model_ema']
        print('[INFO] Loaded model_ema weights.')
    elif 'model' in ckpt:
        state = ckpt['model']
        print('[INFO] Loaded model weights.')
    else:
        state = ckpt
    clean_state = strip_module_prefix(state)

    if args.vanilla:
        use_asdc = False
        use_sgaff = False
        use_freq_lka = False
        use_dysample = False
        proj_dim = 0
    else:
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
        if args.no_asdc:
            use_asdc = False
        if args.no_sgaff:
            use_sgaff = False
        if args.no_freq_lka:
            use_freq_lka = False
        if args.no_dysample:
            use_dysample = False
        proj_dim = cfg.get('proj_dim', 64) if any('proj_head.' in k for k in clean_state) else 0

    print(
        f'[INFO] Decoder arch: ASDC={use_asdc} | SGAFF={use_sgaff} | '
        f'Freq-LKA={use_freq_lka} | DySample={use_dysample} | proj_dim={proj_dim}'
    )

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
            f'Checkpoint state_dict mismatch for {args.checkpoint}!\n'
            f'Missing keys: {missing[:8]} (total {len(missing)})\n'
            f'Unexpected keys: {unexpected[:8]} (total {len(unexpected)})'
        )
    model.to(device).eval()

    all_results = {}
    for ds_name in args.datasets:
        split_file = Path(args.splits_dir) / f'test_{ds_name.lower()}.txt'
        if not split_file.is_file():
            print(f'[WARN] Missing split file {split_file}, skipping {ds_name}.')
            continue

        ds = CODSemiDataset(data_root, mode='test', size=eval_size, id_path=str(split_file), eval_size=eval_size)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=(device.type == 'cuda'))
        save_sub = os.path.join(args.save_preds, ds_name) if args.save_preds else None
        res = evaluate_dataset(model, loader, device, save_dir=save_sub, ds_name=ds_name)
        all_results[ds_name] = res
        print(
            f'[{ds_name:8s}] ({res["count"]:4d} imgs) '
            f'F_beta^w: {res["F_beta_w"]:.4f} | E_phi: {res["E_phi"]:.4f} '
            f'(max: {res["maxE_phi"]:.4f}) | S_alpha: {res["S_alpha"]:.4f} | M: {res["MAE"]:.4f}',
            flush=True,
        )

    if all_results:
        print('\n=== Markdown Summary ===')
        print('| Dataset | $F_\\beta^\\omega\\uparrow$ | $E_\\phi\\uparrow$ | $S_\\alpha\\uparrow$ | $M\\downarrow$ |')
        print('| :--- | :---: | :---: | :---: | :---: |')
        for ds_name, res in all_results.items():
            print(
                f'| {ds_name} | {res["F_beta_w"]:.3f} | {res["E_phi"]:.3f} '
                f'| {res["S_alpha"]:.3f} | {res["MAE"]:.3f} |'
            )

        print('\n=== LaTeX Row (NC4K / COD10K / CAMO order, matching SRFNet Table 1) ===')
        cells = []
        for ds_name in ['NC4K', 'COD10K', 'CAMO']:
            if ds_name in all_results:
                r = all_results[ds_name]
                cells.append(f'{r["F_beta_w"]:.3f} & {r["E_phi"]:.3f} & {r["S_alpha"]:.3f} & {r["MAE"]:.3f}')
            else:
                cells.append('- & - & - & -')
        print(' & '.join(cells) + r' \\')


if __name__ == '__main__':
    main()
