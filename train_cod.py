#!/usr/bin/env python3
"""Unified Semi-Supervised Camouflaged Object Detection (COD) Training Script (Route B).

Built on UniMatch-V2 (TPAMI 2025, DINOv2 + DPT + Complementary Channel Dropout),
completely distinct from Chapter 3 SRFNet (zero FFT/edge priors), featuring:

Methods (`--method`):
  - supervised      : Labeled-only lower bound (or --with-cod-arch 100% upper bound)
  - fixmatch        : EMA-Teacher weak-to-strong consistency baseline
  - unimatch_v2     : Vanilla UniMatch-V2 baseline adapted to binary COD
  - unimatch_v2_cod : Proposed Chapter 4 method (Route B):
                      * Net Module 1 (`--no-asdc`): ASDC (Strip Pooling CVPR 2020 + ASPP)
                      * Net Module 2 (`--no-sgaff`, `--no-dysample`): SGAFF Decoder
                        (VAN/LKA CVMJ 2023 + Attention U-Net Gate MIDL 2018 + AFF/MS-CAM
                        WACV 2021) + DySample (ICCV 2023) dynamic point-sampling head
                      * Semi-Supervised (`--no-mutual-consist`): Complementary-View Mutual
                        JS Consistency on low-confidence (<0.95) uncertain pixels
                      * Loss (`--no-cod-loss`): CODStructureLoss (wbce + 0.3 * wiou)
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import logging
import math
import os
import pprint
import random

import numpy as np
import torch
from torch import nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.cod import CODSemiDataset
from model.semseg.dpt import DPT
from util.cod_metrics import evaluate_cod
from util.cod_semi_modules import (
    AgreementThresholding,
    CODStructureLoss,
    ComplementaryMutualConsistency,
    FlipEquivariantPurifier,
    compute_guarded_masked_dice,
    compute_pre_cutmix_boundary_weight,
)
from util.utils import AverageMeter, count_params, init_log


MODEL_CONFIGS = {
    'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_runtime(device_arg: str):
    """Initialize multi-GPU DDP when launched with torchrun/SLURM, or single-device fallback."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        backend = 'nccl' if (device_arg == 'cuda' and torch.cuda.is_available()) else 'gloo'
        if backend == 'nccl':
            torch.cuda.set_device(local_rank)
            device = torch.device(f'cuda:{local_rank}')
        else:
            device = torch.device('cpu')
        dist.init_process_group(backend=backend, world_size=world_size, rank=rank)
        return rank, world_size, local_rank, device, True

    if device_arg == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    return 0, 1, 0, device, False


def build_parser():
    parser = argparse.ArgumentParser(description='UniMatch-V2 Semi-Supervised COD Training')
    parser.add_argument(
        '--method',
        type=str,
        default='unimatch_v2_cod',
        choices=['supervised', 'fixmatch', 'unimatch_v2', 'unimatch_v2_cod'],
    )
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--labeled-id-path', type=str, required=True)
    parser.add_argument('--unlabeled-id-path', type=str, default=None)
    parser.add_argument('--val-id-path', type=str, default='splits/cod/val.txt')
    parser.add_argument('--data-root', type=str, default=None, help='Override data_root in YAML')
    parser.add_argument('--pretrained-path', type=str, default=None, help='Override DINOv2 pretrained weight path')
    parser.add_argument('--no-pretrained', action='store_true', help='Skip loading DINOv2 weights (for smoke tests)')
    parser.add_argument('--save-path', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--max-steps', type=int, default=None, help='Optional cap on steps per epoch (for quick tests)')
    # Architectural ablation CLI overrides (Route B)
    parser.add_argument('--no-asdc', action='store_true', help='Disable Net Module 1 (ASDC bottleneck module)')
    parser.add_argument(
        '--no-sgaff', action='store_true',
        help='Disable Net Module 2a (SGAFF fusion blocks replacing FeatureFusionBlock)',
    )
    parser.add_argument(
        '--no-freq-lka', '--no-freq-fusion', dest='no_freq_lka', action='store_true',
        help='Disable legacy Freq-LKA fusion blocks',
    )
    parser.add_argument('--no-dysample', action='store_true', help='Disable Net Module 2b (DySample upsampling head)')
    parser.add_argument(
        '--with-cod-arch', action='store_true',
        help='Also enable COD decoder architecture when --method supervised is used',
    )
    parser.add_argument(
        '--grad-accum', type=int, default=None,
        help='Override gradient accumulation micro-steps from config',
    )
    # Loss & semi-supervised CLI overrides
    parser.add_argument('--no-cod-loss', action='store_true', help='Disable CODStructureLoss (revert to CE)')
    parser.add_argument(
        '--with-mutual-consist', action='store_true',
        help='Enable complementary-view mutual JS consistency on uncertain pixels',
    )
    parser.add_argument(
        '--no-agree-thresh', '--no-dynamic-thresh', dest='no_agree_thresh', action='store_true',
        help='Disable agreement foreground rescue',
    )
    parser.add_argument(
        '--no-flip-purify', '--no-rot-consist', dest='no_flip_purify', action='store_true',
        help='Disable flip-equivariant teacher purifier',
    )
    parser.add_argument(
        '--no-mutual-consist', '--no-proto-contrast', dest='no_mutual_consist', action='store_true',
        help='Disable complementary-view mutual JS consistency',
    )
    return parser


def main():
    args = build_parser().parse_args()
    cfg = yaml.safe_load(open(args.config, 'r', encoding='utf-8'))

    if args.data_root is not None:
        cfg['data_root'] = args.data_root

    grad_accum = max(1, int(args.grad_accum if args.grad_accum is not None else cfg.get('grad_accum', 1)))

    # Resolve architectural and training module flags cleanly according to --method and CLI overrides
    if args.method == 'unimatch_v2_cod':
        use_asdc = bool(cfg.get('use_asdc', True)) and (not args.no_asdc)
        use_sgaff = bool(cfg.get('use_sgaff', True)) and (not args.no_sgaff)
        use_freq_lka = (not use_sgaff) and bool(cfg.get('use_freq_lka', False)) and (not args.no_freq_lka)
        use_dysample = bool(cfg.get('use_dysample', True)) and (not args.no_dysample)
        use_cod_loss = bool(cfg.get('use_cod_loss', True)) and (not args.no_cod_loss)
        use_flip_purify = bool(cfg.get('use_flip_purify', False)) and (not args.no_flip_purify)
        use_agree_thresh = bool(cfg.get('use_agree_thresh', False)) and (not args.no_agree_thresh)
        use_mutual_consist = (
            bool(cfg.get('use_mutual_consist', True)) or args.with_mutual_consist
        ) and (not args.no_mutual_consist)
    elif args.method == 'supervised':
        if args.with_cod_arch:
            use_asdc = bool(cfg.get('use_asdc', True)) and (not args.no_asdc)
            use_sgaff = bool(cfg.get('use_sgaff', True)) and (not args.no_sgaff)
            use_freq_lka = (not use_sgaff) and bool(cfg.get('use_freq_lka', False)) and (not args.no_freq_lka)
            use_dysample = bool(cfg.get('use_dysample', True)) and (not args.no_dysample)
        else:
            use_asdc = False
            use_sgaff = False
            use_freq_lka = False
            use_dysample = False
        use_cod_loss = bool(cfg.get('use_cod_loss', True)) and (not args.no_cod_loss)
        use_flip_purify = False
        use_agree_thresh = False
        use_mutual_consist = False
    else:
        # Vanilla FixMatch / UniMatch-V2 baselines: standard DPT decoder, CE & fixed threshold
        use_asdc = False
        use_sgaff = False
        use_freq_lka = False
        use_dysample = False
        use_cod_loss = False
        use_flip_purify = False
        use_agree_thresh = False
        use_mutual_consist = False

    rank, world_size, local_rank, device, distributed = init_runtime(args.device)
    set_seed(args.seed + rank)

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    writer = None
    if rank == 0:
        os.makedirs(args.save_path, exist_ok=True)
        writer = SummaryWriter(args.save_path)
        summary = {
            **cfg,
            **vars(args),
            'grad_accum': grad_accum,
            'world_size': world_size,
            'resolved_modules': {
                'use_asdc': use_asdc,
                'use_sgaff': use_sgaff,
                'use_freq_lka': use_freq_lka,
                'use_dysample': use_dysample,
                'use_cod_loss': use_cod_loss,
                'use_flip_purify': use_flip_purify,
                'use_agree_thresh': use_agree_thresh,
                'use_mutual_consist': use_mutual_consist,
            },
        }
        logger.info('{}\n'.format(pprint.pformat(summary)))

    if device.type == 'cuda':
        cudnn.enabled = True
        cudnn.benchmark = True

    size_key = cfg['backbone'].split('_')[-1]
    model = DPT(
        **MODEL_CONFIGS[size_key],
        nclass=cfg['nclass'],
        use_asdc=use_asdc,
        use_freq_lka=use_freq_lka,
        use_sgaff=use_sgaff,
        use_dysample=use_dysample,
    )

    if not args.no_pretrained:
        pretrain_path = args.pretrained_path or cfg.get('pretrained_path') or f'./pretrained/{cfg["backbone"]}.pth'
        if not os.path.isfile(pretrain_path):
            raise FileNotFoundError(
                f'Pretrained DINOv2 weights not found at {pretrain_path}. '
                f'Please download {cfg["backbone"]}.pth into ./pretrained/ (see README_COD.md).'
            )
        state_dict = torch.load(pretrain_path, map_location='cpu')
        model.backbone.load_state_dict(state_dict, strict=True)
        if rank == 0:
            logger.info(f'Loaded DINOv2 pretrained backbone from {pretrain_path}')

    if cfg.get('lock_backbone', False):
        model.lock_backbone()

    optimizer = AdamW(
        [
            {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['lr']},
            {
                'params': [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad],
                'lr': cfg['lr'] * cfg['lr_multi'],
            },
        ],
        lr=cfg['lr'],
        betas=(0.9, 0.999),
        weight_decay=cfg.get('weight_decay', 0.01),
    )

    if rank == 0:
        logger.info('Total params: {:.2f}M | Encoder: {:.2f}M | Decoder: {:.2f}M'.format(
            count_params(model), count_params(model.backbone), count_params(model.head)
        ))

    if distributed and device.type == 'cuda':
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)

    if distributed:
        ddp_kwargs = {'broadcast_buffers': False, 'find_unused_parameters': True}
        if device.type == 'cuda':
            ddp_kwargs.update({'device_ids': [local_rank], 'output_device': local_rank})
        model = nn.parallel.DistributedDataParallel(model, **ddp_kwargs)

    model_ema = None
    if args.method != 'supervised':
        model_ema = deepcopy(model)
        model_ema.eval()
        for p in model_ema.parameters():
            p.requires_grad = False

    # ---- Losses & Chapter 4 Modules (v3) ----
    ignore_idx = cfg.get('ignore_index', 255)
    if use_cod_loss:
        criterion_l = CODStructureLoss(
            ignore_index=ignore_idx,
            boundary_weight=cfg.get('boundary_weight', 2.0),
            iou_weight=cfg.get('iou_weight', 0.3),
        ).to(device)
        unsup_boundary_weight = float(cfg.get('unsup_boundary_weight', 1.0))
        unsup_dice_weight = float(cfg.get('unsup_dice_weight', 0.15))
        unsup_dice_min_fg = int(cfg.get('unsup_dice_min_fg', 32))
    else:
        criterion_l = nn.CrossEntropyLoss(ignore_index=ignore_idx).to(device)
        unsup_boundary_weight = 0.0
        unsup_dice_weight = 0.0
        unsup_dice_min_fg = 32
    criterion_u = nn.CrossEntropyLoss(reduction='none').to(device)

    flip_purifier = None
    if use_flip_purify:
        flip_purifier = FlipEquivariantPurifier(
            pixel_gamma=float(cfg.get('flip_pixel_gamma', 1.0)),
        )

    agree_thresh = None
    if use_agree_thresh:
        agree_thresh = AgreementThresholding(
            bg_thresh=float(cfg.get('conf_thresh', 0.95)),
            fg_agree_thresh=float(cfg.get('fg_agree_thresh', 0.90)),
            fg_agree_diff=float(cfg.get('fg_agree_diff', 0.10)),
        )

    mutual_consist = None
    if use_mutual_consist:
        mutual_consist = ComplementaryMutualConsistency(
            min_uncertain_pixels=int(cfg.get('mutual_min_pixels', 16)),
            peer_conf_thresh=float(cfg.get('mutual_peer_conf', 0.75)),
        )
    mutual_weight = float(cfg.get('mutual_loss_weight', 0.10))
    u_weight = float(cfg.get('unsup_loss_weight', 1.0))

    # ---- Datasets & Loaders ----
    crop_size = cfg['crop_size']
    eval_size = cfg.get('eval_size', crop_size)
    scale_min = cfg.get('scale_min', 0.75)
    num_workers = cfg.get('num_workers', 4 if device.type == 'cuda' else 0)
    pin_mem = device.type == 'cuda'

    if args.method == 'supervised':
        n_upsample = cfg.get('supervised_nsample', 3636)
        trainset_l = CODSemiDataset(
            cfg['data_root'], 'train_l', crop_size, args.labeled_id_path,
            nsample=n_upsample, scale_min=scale_min,
        )
        trainset_u = None
    else:
        if not args.unlabeled_id_path:
            raise ValueError('--unlabeled-id-path is required for semi-supervised methods')
        trainset_u = CODSemiDataset(
            cfg['data_root'], 'train_u', crop_size, args.unlabeled_id_path, scale_min=scale_min
        )
        trainset_l = CODSemiDataset(
            cfg['data_root'], 'train_l', crop_size, args.labeled_id_path,
            nsample=len(trainset_u.ids), scale_min=scale_min,
        )

    valset_full = CODSemiDataset(
        cfg['data_root'], 'val', size=eval_size, id_path=args.val_id_path, eval_size=eval_size
    )
    if distributed:
        val_indices = list(range(rank, len(valset_full), world_size))
        valset = Subset(valset_full, val_indices)
    else:
        valset = valset_full

    batch_size = cfg['batch_size']
    if args.method == 'supervised':
        batch_size = cfg.get('supervised_batch_size', batch_size * 2)

    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l) if distributed else None
    trainloader_l = DataLoader(
        trainset_l, batch_size=batch_size, shuffle=(trainsampler_l is None),
        pin_memory=pin_mem, num_workers=num_workers, drop_last=True, sampler=trainsampler_l,
    )

    if trainset_u is not None:
        trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u) if distributed else None
        trainloader_u = DataLoader(
            trainset_u, batch_size=batch_size, shuffle=(trainsampler_u is None),
            pin_memory=pin_mem, num_workers=num_workers, drop_last=True, sampler=trainsampler_u,
        )
        steps_per_epoch = min(len(trainloader_l), len(trainloader_u))
    else:
        trainsampler_u = None
        trainloader_u = None
        steps_per_epoch = len(trainloader_l)

    if args.max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)

    valloader = DataLoader(
        valset, batch_size=1, shuffle=False, pin_memory=pin_mem,
        num_workers=min(2, num_workers), drop_last=False,
    )

    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / grad_accum))
    total_iters = max(opt_steps_per_epoch * cfg['epochs'], 1)
    previous_best, previous_best_ema = -1e9, -1e9
    best_epoch, best_epoch_ema = 0, 0
    start_epoch = -1
    opt_step = 0

    arch_cfg = {
        'use_asdc': use_asdc,
        'use_sgaff': use_sgaff,
        'use_freq_lka': use_freq_lka,
        'use_dysample': use_dysample,
    }
    latest_ckpt = os.path.join(args.save_path, 'latest.pth')
    if os.path.isfile(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location='cpu')
        ckpt_arch = ckpt.get('arch_cfg')
        if ckpt_arch is not None and ckpt_arch != arch_cfg:
            raise RuntimeError(
                f'Incompatible architecture in {latest_ckpt}: saved={ckpt_arch}, current={arch_cfg}. '
                f'Please move or delete {args.save_path} before launching a new architecture run.'
            )
        try:
            model.load_state_dict(ckpt['model'])
        except RuntimeError as exc:
            raise RuntimeError(
                f'Failed to resume from {latest_ckpt} (likely an older model version). '
                f'Please move or delete {args.save_path} first. Original error: {exc}'
            ) from exc
        if model_ema is not None and 'model_ema' in ckpt:
            model_ema.load_state_dict(ckpt['model_ema'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch']
        opt_step = int(ckpt.get('opt_step', (start_epoch + 1) * opt_steps_per_epoch))
        previous_best = ckpt.get('previous_best', previous_best)
        previous_best_ema = ckpt.get('previous_best_ema', previous_best_ema)
        best_epoch = ckpt.get('best_epoch', 0)
        best_epoch_ema = ckpt.get('best_epoch_ema', 0)
        if rank == 0:
            logger.info(f'************ Resumed from checkpoint at epoch {start_epoch}')

    for epoch in range(start_epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info(
                f'===========> Epoch: {epoch}/{cfg["epochs"] - 1}, '
                f'Best score: {previous_best:.4f} (@ep-{best_epoch}), '
                f'EMA best: {previous_best_ema:.4f} (@ep-{best_epoch_ema})'
            )

        total_loss = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_u = AverageMeter()
        total_loss_m = AverageMeter()
        total_mask_ratio = AverageMeter()

        if trainsampler_l is not None:
            trainsampler_l.set_epoch(epoch)
        if trainsampler_u is not None:
            trainsampler_u.set_epoch(epoch)

        model.train()

        if args.method == 'supervised':
            iterator = enumerate(trainloader_l)
        else:
            iterator = enumerate(zip(trainloader_l, trainloader_u))

        for i, batch in iterator:
            if args.max_steps is not None and i >= args.max_steps:
                break

            if args.method == 'supervised':
                img_x, mask_x = batch
                img_x = img_x.to(device, non_blocking=True)
                mask_x = mask_x.to(device, non_blocking=True)

                pred_x = model(img_x)
                loss_x = criterion_l(pred_x, mask_x)
                loss_u = torch.tensor(0.0, device=device)
                loss_m = torch.tensor(0.0, device=device)
                mask_ratio_val = 0.0
                loss = loss_x
            else:
                (img_x, mask_x), (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2) = batch
                img_x = img_x.to(device, non_blocking=True)
                mask_x = mask_x.to(device, non_blocking=True)
                img_u_w = img_u_w.to(device, non_blocking=True)
                img_u_s1 = img_u_s1.to(device, non_blocking=True)
                img_u_s2 = img_u_s2.to(device, non_blocking=True)
                ignore_mask = ignore_mask.to(device, non_blocking=True)
                cutmix_box1 = cutmix_box1.to(device, non_blocking=True)
                cutmix_box2 = cutmix_box2.to(device, non_blocking=True)

                # ---- Teacher Pseudo-Labeling (with optional Module 2a flip purifier) ----
                with torch.no_grad():
                    if flip_purifier is not None:
                        probs_u_w, probs_orig, probs_flip, pix_w = flip_purifier(model_ema, img_u_w)
                    else:
                        pred_u_w = model_ema(img_u_w).detach()
                        probs_u_w = torch.softmax(pred_u_w, dim=1)
                        probs_orig = probs_flip = None
                        pix_w = torch.ones_like(ignore_mask, dtype=torch.float32)

                    conf_u_w, mask_u_w = probs_u_w.max(dim=1)

                    if agree_thresh is not None:
                        valid_orig = agree_thresh.build_valid_mask(
                            probs_u_w, ignore_mask, probs_orig=probs_orig, probs_flip=probs_flip
                        )
                    else:
                        valid_orig = (conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)

                    # Module 1: Pre-CutMix teacher boundary weight map (no CutMix seam leakage)
                    weit_u_orig = compute_pre_cutmix_boundary_weight(
                        probs_u_w, boundary_weight=unsup_boundary_weight
                    )

                # ---- Apply CutMix to strong view 1 & align targets/weights ----
                cm1_img = cutmix_box1.unsqueeze(1).expand_as(img_u_s1) == 1
                img_u_s1[cm1_img] = img_u_s1.flip(0)[cm1_img]

                cm1_2d = cutmix_box1 == 1
                mask_u_w_cm1 = mask_u_w.clone()
                ignore_cm1 = ignore_mask.clone()
                valid_cm1 = valid_orig.clone()
                pix_w_cm1 = pix_w.clone()
                weit_u_cm1 = weit_u_orig.clone()

                mask_u_w_cm1[cm1_2d] = mask_u_w.flip(0)[cm1_2d]
                ignore_cm1[cm1_2d] = ignore_mask.flip(0)[cm1_2d]
                valid_cm1[cm1_2d] = valid_orig.flip(0)[cm1_2d]
                pix_w_cm1[cm1_2d] = pix_w.flip(0)[cm1_2d]
                weit_u_cm1[cm1_2d] = weit_u_orig.flip(0)[cm1_2d]

                if args.method == 'fixmatch':
                    pred_x = model(img_x)
                    pred_u_s1 = model(img_u_s1)
                    loss_x = criterion_l(pred_x, mask_x)

                    loss_u = (criterion_u(pred_u_s1, mask_u_w_cm1) * valid_cm1.float()).sum() / (
                        (ignore_cm1 != 255).float().sum().clamp(min=1.0)
                    )
                    loss_m = torch.tensor(0.0, device=device)
                else:
                    # UniMatch-V2 & UniMatch-V2-COD: dual strong views + complementary channel dropout
                    cm2_img = cutmix_box2.unsqueeze(1).expand_as(img_u_s2) == 1
                    img_u_s2[cm2_img] = img_u_s2.flip(0)[cm2_img]

                    cm2_2d = cutmix_box2 == 1
                    mask_u_w_cm2 = mask_u_w.clone()
                    ignore_cm2 = ignore_mask.clone()
                    valid_cm2 = valid_orig.clone()
                    pix_w_cm2 = pix_w.clone()
                    weit_u_cm2 = weit_u_orig.clone()

                    mask_u_w_cm2[cm2_2d] = mask_u_w.flip(0)[cm2_2d]
                    ignore_cm2[cm2_2d] = ignore_mask.flip(0)[cm2_2d]
                    valid_cm2[cm2_2d] = valid_orig.flip(0)[cm2_2d]
                    pix_w_cm2[cm2_2d] = pix_w.flip(0)[cm2_2d]
                    weit_u_cm2[cm2_2d] = weit_u_orig.flip(0)[cm2_2d]

                    pred_x = model(img_x)
                    pred_u_s1, pred_u_s2 = model(
                        torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True
                    ).chunk(2, dim=0)

                    loss_x = criterion_l(pred_x, mask_x)

                    def _compute_branch_u(pred_u, target_cm, valid_cm, ignore_cm, pix_w_cm, weit_cm):
                        denom = (ignore_cm != 255).float().sum().clamp(min=1.0)
                        if valid_cm.any() and flip_purifier is not None:
                            mean_pw = pix_w_cm[valid_cm].mean().clamp(min=0.5)
                            rel_pw = pix_w_cm / mean_pw
                        else:
                            rel_pw = torch.ones_like(pix_w_cm)
                        w_tot = weit_cm * rel_pw * valid_cm.float()
                        loss_ce = (criterion_u(pred_u, target_cm) * w_tot).sum() / denom

                        if unsup_dice_weight > 0.0:
                            loss_dice = compute_guarded_masked_dice(
                                pred_u, target_cm, valid_cm, min_fg_pixels=unsup_dice_min_fg
                            )
                            return loss_ce + unsup_dice_weight * loss_dice
                        return loss_ce

                    loss_u_s1 = _compute_branch_u(
                        pred_u_s1, mask_u_w_cm1, valid_cm1, ignore_cm1, pix_w_cm1, weit_u_cm1
                    )
                    loss_u_s2 = _compute_branch_u(
                        pred_u_s2, mask_u_w_cm2, valid_cm2, ignore_cm2, pix_w_cm2, weit_u_cm2
                    )
                    loss_u = 0.5 * (loss_u_s1 + loss_u_s2)

                    # Module 3 (Option B): Teacher-anchored asymmetric peer consistency on non-CutMix uncertain pixels
                    if mutual_consist is not None:
                        loss_m = mutual_consist(
                            pred_u_s1,
                            pred_u_s2,
                            cutmix_box1,
                            cutmix_box2,
                            valid_orig,
                            ignore_mask,
                            probs_u_w=probs_u_w,
                        )
                    else:
                        loss_m = torch.tensor(0.0, device=device)

                mask_ratio_val = (
                    valid_orig.float().sum() / (ignore_mask != 255).float().sum().clamp(min=1.0)
                ).item()
                loss = (loss_x + u_weight * loss_u) / (1.0 + u_weight) + mutual_weight * loss_m

            if (i % grad_accum) == 0:
                optimizer.zero_grad()

            win_start = (i // grad_accum) * grad_accum
            win_end = min(win_start + grad_accum, steps_per_epoch)
            accum_len = max(1, win_end - win_start)
            is_accum_step = ((i + 1) == win_end)

            sync_ctx = model.no_sync() if (distributed and not is_accum_step) else nullcontext()
            with sync_ctx:
                (loss / float(accum_len)).backward()

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_u.update(loss_u.item())
            total_loss_m.update(loss_m.item())
            total_mask_ratio.update(mask_ratio_val)

            if is_accum_step:
                optimizer.step()
                lr = cfg['lr'] * (1.0 - min(opt_step / total_iters, 0.999)) ** 0.9
                optimizer.param_groups[0]['lr'] = lr
                optimizer.param_groups[1]['lr'] = lr * cfg['lr_multi']

                # Update EMA Teacher once per optimizer step
                if model_ema is not None:
                    ema_ratio = min(1.0 - 1.0 / (opt_step + 1), cfg.get('ema_decay', 0.996))
                    with torch.no_grad():
                        for p, p_ema in zip(model.parameters(), model_ema.parameters()):
                            p_ema.copy_(p_ema * ema_ratio + p.detach() * (1.0 - ema_ratio))
                        for b, b_ema in zip(model.buffers(), model_ema.buffers()):
                            b_ema.copy_(b_ema * ema_ratio + b.detach() * (1.0 - ema_ratio))

                if rank == 0 and writer is not None:
                    writer.add_scalar('train/loss_all', loss.item(), opt_step)
                    writer.add_scalar('train/loss_x', loss_x.item(), opt_step)
                    writer.add_scalar('train/loss_u', loss_u.item(), opt_step)
                    writer.add_scalar('train/loss_m', loss_m.item(), opt_step)
                    writer.add_scalar('train/mask_ratio', mask_ratio_val, opt_step)

                opt_step += 1

            log_interval = max(1, steps_per_epoch // 8)
            if (i % log_interval == 0) and (rank == 0):
                cur_lr = optimizer.param_groups[0]['lr']
                logger.info(
                    f'Iter {i:4d}/{steps_per_epoch} | LR: {cur_lr:.7f} | '
                    f'Loss: {total_loss.avg:.4f} (x:{total_loss_x.avg:.4f}, u:{total_loss_u.avg:.4f}, '
                    f'm:{total_loss_m.avg:.4f}) | MaskRatio: {total_mask_ratio.avg:.3f}'
                )

        # ---- Standard 4-Metric COD Validation ----
        res_stu = evaluate_cod(model, valloader, device, distributed=distributed)
        res_ema = (
            evaluate_cod(model_ema, valloader, device, distributed=distributed)
            if model_ema is not None else None
        )

        if rank == 0:
            logger.info(
                f'***** Val Student ({res_stu["count"]} imgs) ***** '
                f'F_beta^w: {res_stu["F_beta_w"]:.4f} | E_phi: {res_stu["E_phi"]:.4f} | '
                f'S_alpha: {res_stu["S_alpha"]:.4f} | M: {res_stu["MAE"]:.4f} | Score: {res_stu["score"]:.4f}'
            )
            if writer is not None:
                for k in ('F_beta_w', 'E_phi', 'S_alpha', 'MAE', 'score'):
                    writer.add_scalar(f'val_student/{k}', res_stu[k], epoch)

            if res_ema is not None:
                logger.info(
                    f'***** Val EMA     ({res_ema["count"]} imgs) ***** '
                    f'F_beta^w: {res_ema["F_beta_w"]:.4f} | E_phi: {res_ema["E_phi"]:.4f} | '
                    f'S_alpha: {res_ema["S_alpha"]:.4f} | M: {res_ema["MAE"]:.4f} | Score: {res_ema["score"]:.4f}\n'
                )
                if writer is not None:
                    for k in ('F_beta_w', 'E_phi', 'S_alpha', 'MAE', 'score'):
                        writer.add_scalar(f'val_ema/{k}', res_ema[k], epoch)

        is_best = res_stu['score'] > previous_best
        if is_best:
            previous_best = res_stu['score']
            best_epoch = epoch

        is_best_ema = (res_ema is not None) and (res_ema['score'] > previous_best_ema)
        if is_best_ema:
            previous_best_ema = res_ema['score']
            best_epoch_ema = epoch

        if rank == 0:
            ckpt = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'opt_step': opt_step,
                'previous_best': previous_best,
                'previous_best_ema': previous_best_ema,
                'best_epoch': best_epoch,
                'best_epoch_ema': best_epoch_ema,
                'val_student': res_stu,
                'arch_cfg': arch_cfg,
            }
            if model_ema is not None:
                ckpt['model_ema'] = model_ema.state_dict()
                ckpt['val_ema'] = res_ema

            torch.save(ckpt, latest_ckpt)
            if is_best:
                torch.save(ckpt, os.path.join(args.save_path, 'best.pth'))
            if is_best_ema:
                torch.save(ckpt, os.path.join(args.save_path, 'best_ema.pth'))

    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
