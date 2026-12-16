#!/usr/bin/env python3
"""Unified Semi-Supervised Camouflaged Object Detection (COD) Training Script.

Built on UniMatch-V2 (TPAMI 2025, DINOv2 + DPT + Complementary Channel Dropout),
supporting all Chapter 4 comparative baselines and ablation configurations in one
reproducible multi-GPU DDP (and single-GPU / CPU-test) codebase:

Methods (`--method`):
  - supervised      : Labeled-only lower bound (or 100% full-supervised upper bound)
  - fixmatch        : EMA-Teacher weak-to-strong consistency baseline
  - unimatch_v2     : Vanilla UniMatch-V2 baseline adapted to binary COD
  - unimatch_v2_cod : Proposed Chapter 4 method with modular toggles:
                      * Module 1: DecoupledDynamicThreshold (FreeMatch-style fg/bg EMA)
                      * Module 2: RotationConsistencyPurifier (lossless rot90 dual-view)
                      * Module 3: CleanPrototypeContrastiveLoss (GT-clean prototype bank)
                      * Labeled CODStructureLoss (boundary-weighted BCE + weighted IoU)

Multi-GPU launch (2~4 GPUs):
    torchrun --nproc_per_node=4 --master_port=29501 train_cod.py \
        --method unimatch_v2_cod \
        --config configs/cod_dinov2_small.yaml \
        --labeled-id-path splits/cod/10p/labeled.txt \
        --unlabeled-id-path splits/cod/10p/unlabeled.txt \
        --val-id-path splits/cod/val.txt \
        --save-path exp/cod/unimatch_v2_cod/dinov2_small/10p
"""

import argparse
from copy import deepcopy
import logging
import os
import pprint
import random

import numpy as np
import torch
from torch import nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.cod import CODSemiDataset
from model.semseg.dpt import DPT
from util.cod_metrics import evaluate_cod
from util.cod_semi_modules import (
    CODStructureLoss,
    CleanPrototypeContrastiveLoss,
    DecoupledDynamicThreshold,
    RotationConsistencyPurifier,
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
    # Ablation CLI overrides (override YAML booleans when specified)
    parser.add_argument('--no-cod-loss', action='store_true', help='Ablation: disable CODStructureLoss (use plain CE)')
    parser.add_argument('--no-dynamic-thresh', action='store_true', help='Ablation: disable Module 1 dynamic threshold')
    parser.add_argument('--no-rot-consist', action='store_true', help='Ablation: disable Module 2 rotation purifier')
    parser.add_argument('--no-proto-contrast', action='store_true', help='Ablation: disable Module 3 prototype contrast')
    return parser


def main():
    args = build_parser().parse_args()
    cfg = yaml.safe_load(open(args.config, 'r', encoding='utf-8'))

    if args.data_root is not None:
        cfg['data_root'] = args.data_root

    # Resolve module flags cleanly according to --method and CLI ablation overrides
    if args.method == 'unimatch_v2_cod':
        use_cod_loss = cfg.get('use_cod_loss', True) and (not args.no_cod_loss)
        use_dynamic_thresh = cfg.get('use_dynamic_thresh', True) and (not args.no_dynamic_thresh)
        use_rot_consist = cfg.get('use_rot_consistency', True) and (not args.no_rot_consist)
        use_proto_contrast = cfg.get('use_proto_contrast', True) and (not args.no_proto_contrast)
    elif args.method == 'supervised':
        use_cod_loss = cfg.get('use_cod_loss', True) and (not args.no_cod_loss)
        use_dynamic_thresh = False
        use_rot_consist = False
        use_proto_contrast = False
    else:
        # Vanilla FixMatch / UniMatch-V2 baselines use standard CE & fixed confidence threshold
        use_cod_loss = False
        use_dynamic_thresh = False
        use_rot_consist = False
        use_proto_contrast = False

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
            'world_size': world_size,
            'resolved_modules': {
                'use_cod_loss': use_cod_loss,
                'use_dynamic_thresh': use_dynamic_thresh,
                'use_rot_consist': use_rot_consist,
                'use_proto_contrast': use_proto_contrast,
            },
        }
        logger.info('{}\n'.format(pprint.pformat(summary)))

    if device.type == 'cuda':
        cudnn.enabled = True
        cudnn.benchmark = True

    size_key = cfg['backbone'].split('_')[-1]
    proj_dim = cfg.get('proj_dim', 64) if use_proto_contrast else 0
    model = DPT(**MODEL_CONFIGS[size_key], nclass=cfg['nclass'], proj_dim=proj_dim)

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

    # EMA Teacher (for all semi-supervised methods)
    model_ema = None
    if args.method != 'supervised':
        model_ema = deepcopy(model)
        model_ema.eval()
        for p in model_ema.parameters():
            p.requires_grad = False

    # Losses & Chapter 4 modules (v2)
    ignore_idx = cfg.get('ignore_index', 255)
    if use_cod_loss:
        criterion_l = CODStructureLoss(
            ignore_index=ignore_idx,
            boundary_weight=cfg.get('boundary_weight', 2.0),
            iou_weight=cfg.get('iou_weight', 0.3),
        ).to(device)
    else:
        criterion_l = nn.CrossEntropyLoss(ignore_index=ignore_idx).to(device)
    criterion_u = nn.CrossEntropyLoss(reduction='none').to(device)

    dyn_thresh = None
    if use_dynamic_thresh:
        dyn_thresh = DecoupledDynamicThreshold(
            momentum=cfg.get('thresh_ema', 0.99),
            bg_init=cfg.get('conf_thresh', 0.95),
            fg_init=cfg.get('fg_thresh_init', 0.90),
            bg_bounds=tuple(cfg.get('bg_thresh_bounds', [0.93, 0.96])),
            fg_bounds=tuple(cfg.get('fg_thresh_bounds', [0.86, 0.94])),
            fg_scale=cfg.get('fg_thresh_scale', 0.97),
            warmup_iters=cfg.get('thresh_warmup_iters', 200),
        )
    soft_u_weight = float(cfg.get('soft_boundary_weight', 0.25)) if use_dynamic_thresh else 0.0
    soft_u_low = float(cfg.get('soft_boundary_low', 0.60))

    rot_purifier = None
    if use_rot_consist:
        rot_purifier = RotationConsistencyPurifier(
            pixel_gamma=cfg.get('rot_pixel_gamma', 1.5),
            min_inst_weight=cfg.get('rot_min_inst_weight', 0.5),
            mode=cfg.get('purifier_mode', 'flip_scale'),
            aux_scale=cfg.get('purifier_aux_scale', 0.85),
        )

    proto_contrast = None
    if use_proto_contrast:
        proto_contrast = CleanPrototypeContrastiveLoss(
            feat_dim=proj_dim,
            temperature=cfg.get('proto_temp', 0.2),
            core_thresh=cfg.get('proto_core_thresh', 0.90),
            ambig_low=cfg.get('proto_ambig_low', 0.50),
            ambig_high=cfg.get('proto_ambig_high', 0.95),
            max_samples_per_image=cfg.get('proto_max_samples_per_img', 512),
        ).to(device)
    proto_weight = float(cfg.get('proto_loss_weight', 0.02))
    u_weight = float(cfg.get('unsup_loss_weight', 1.0))

    # Datasets & Loaders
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
    # Exact non-overlapping sharding across DDP ranks (avoids DistributedSampler duplicate padding)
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

    total_iters = max(steps_per_epoch * cfg['epochs'], 1)
    previous_best, previous_best_ema = -1e9, -1e9
    best_epoch, best_epoch_ema = 0, 0
    start_epoch = -1

    latest_ckpt = os.path.join(args.save_path, 'latest.pth')
    if os.path.isfile(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        if model_ema is not None and 'model_ema' in ckpt:
            model_ema.load_state_dict(ckpt['model_ema'])
        optimizer.load_state_dict(ckpt['optimizer'])
        if dyn_thresh is not None and 'dyn_thresh' in ckpt:
            dyn_thresh.load_state_dict(ckpt['dyn_thresh'])
        if proto_contrast is not None and 'proto_contrast' in ckpt:
            proto_contrast.load_state_dict(ckpt['proto_contrast'], strict=False)
        start_epoch = ckpt['epoch']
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
        total_loss_c = AverageMeter()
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
                loss_c = torch.tensor(0.0, device=device)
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

                # ---- Teacher Pseudo-Labeling (with optional Module 2 rotation purification) ----
                with torch.no_grad():
                    if rot_purifier is not None:
                        probs_u_w, pix_w, inst_w = rot_purifier(model_ema, img_u_w)
                        rel_w = pix_w * inst_w  # [B, H, W]
                    else:
                        pred_u_w = model_ema(img_u_w).detach()
                        probs_u_w = torch.softmax(pred_u_w, dim=1)
                        rel_w = torch.ones_like(ignore_mask, dtype=torch.float32)

                    conf_u_w, mask_u_w = probs_u_w.max(dim=1)

                # ---- Module 1: Update & apply class-decoupled dynamic thresholds ----
                if dyn_thresh is not None:
                    dyn_thresh.update(conf_u_w, mask_u_w, ignore_mask)

                # ---- Apply CutMix to strong views and align pseudo-targets + weights ----
                cm1_img = cutmix_box1.unsqueeze(1).expand_as(img_u_s1) == 1
                img_u_s1[cm1_img] = img_u_s1.flip(0)[cm1_img]

                mask_u_w_cm1 = mask_u_w.clone()
                conf_u_w_cm1 = conf_u_w.clone()
                ignore_cm1 = ignore_mask.clone()
                rel_w_cm1 = rel_w.clone()
                probs_u_w_cm1 = probs_u_w.clone()

                cm1_2d = cutmix_box1 == 1
                mask_u_w_cm1[cm1_2d] = mask_u_w.flip(0)[cm1_2d]
                conf_u_w_cm1[cm1_2d] = conf_u_w.flip(0)[cm1_2d]
                ignore_cm1[cm1_2d] = ignore_mask.flip(0)[cm1_2d]
                rel_w_cm1[cm1_2d] = rel_w.flip(0)[cm1_2d]
                cm1_ch = cm1_2d.unsqueeze(1).expand_as(probs_u_w_cm1)
                probs_u_w_cm1[cm1_ch] = probs_u_w.flip(0)[cm1_ch]

                if args.method == 'fixmatch':
                    pred_x = model(img_x)
                    pred_u_s1 = model(img_u_s1)
                    loss_x = criterion_l(pred_x, mask_x)

                    valid_cm1 = (conf_u_w_cm1 >= cfg['conf_thresh']) & (ignore_cm1 != 255)
                    loss_u = (criterion_u(pred_u_s1, mask_u_w_cm1) * valid_cm1.float()).sum() / (
                        (ignore_cm1 != 255).float().sum().clamp(min=1.0)
                    )
                    loss_c = torch.tensor(0.0, device=device)
                    valid_orig = (conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)
                    mask_ratio_val = (valid_orig.float().sum() / (ignore_mask != 255).float().sum().clamp(min=1.0)).item()
                else:
                    # UniMatch-V2 & UniMatch-V2-COD: dual strong views + complementary channel dropout
                    cm2_img = cutmix_box2.unsqueeze(1).expand_as(img_u_s2) == 1
                    img_u_s2[cm2_img] = img_u_s2.flip(0)[cm2_img]

                    mask_u_w_cm2 = mask_u_w.clone()
                    conf_u_w_cm2 = conf_u_w.clone()
                    ignore_cm2 = ignore_mask.clone()
                    rel_w_cm2 = rel_w.clone()
                    probs_u_w_cm2 = probs_u_w.clone()

                    cm2_2d = cutmix_box2 == 1
                    mask_u_w_cm2[cm2_2d] = mask_u_w.flip(0)[cm2_2d]
                    conf_u_w_cm2[cm2_2d] = conf_u_w.flip(0)[cm2_2d]
                    ignore_cm2[cm2_2d] = ignore_mask.flip(0)[cm2_2d]
                    rel_w_cm2[cm2_2d] = rel_w.flip(0)[cm2_2d]
                    cm2_ch = cm2_2d.unsqueeze(1).expand_as(probs_u_w_cm2)
                    probs_u_w_cm2[cm2_ch] = probs_u_w.flip(0)[cm2_ch]

                    if use_proto_contrast:
                        pred_x, feat_x = model(img_x, return_feat=True)
                        preds_u, feats_u = model(torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True, return_feat=True)
                        pred_u_s1, pred_u_s2 = preds_u.chunk(2, dim=0)
                        feat_u_s1, feat_u_s2 = feats_u.chunk(2, dim=0)
                    else:
                        pred_x = model(img_x)
                        pred_u_s1, pred_u_s2 = model(torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True).chunk(2, dim=0)
                        feat_x = feat_u_s1 = feat_u_s2 = None

                    loss_x = criterion_l(pred_x, mask_x)

                    if dyn_thresh is not None:
                        valid_cm1 = dyn_thresh.build_valid_mask(conf_u_w_cm1, mask_u_w_cm1, ignore_cm1)
                        valid_cm2 = dyn_thresh.build_valid_mask(conf_u_w_cm2, mask_u_w_cm2, ignore_cm2)
                        valid_orig = dyn_thresh.build_valid_mask(conf_u_w, mask_u_w, ignore_mask)
                    else:
                        valid_cm1 = (conf_u_w_cm1 >= cfg['conf_thresh']) & (ignore_cm1 != 255)
                        valid_cm2 = (conf_u_w_cm2 >= cfg['conf_thresh']) & (ignore_cm2 != 255)
                        valid_orig = (conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)

                    # Relative pixel/instance weighting (mean-normalized over valid pixels so
                    # unsupervised gradient magnitude is never starved relative to loss_x!)
                    def _unsup_loss(pred_u, target_hard, probs_soft, rel_w_cm, valid_cm, ignore_cm):
                        denom = (ignore_cm != 255).float().sum().clamp(min=1.0)
                        if valid_cm.any():
                            mean_rel = rel_w_cm[valid_cm].mean().clamp(min=0.5)
                            w_hard = (rel_w_cm / mean_rel) * valid_cm.float()
                        else:
                            w_hard = valid_cm.float()
                        loss_hard = (criterion_u(pred_u, target_hard) * w_hard).sum() / denom

                        if dyn_thresh is not None and soft_u_weight > 0.0:
                            soft_mask = dyn_thresh.build_soft_mask(
                                probs_soft.max(dim=1)[0], target_hard, ignore_cm, soft_low=soft_u_low
                            )
                            if soft_mask.any():
                                log_p = F.log_softmax(pred_u, dim=1)
                                soft_ce = -(probs_soft.detach() * log_p).sum(dim=1)
                                w_soft = rel_w_cm * soft_mask.float()
                                loss_soft = (soft_ce * w_soft).sum() / denom
                                return loss_hard + soft_u_weight * loss_soft
                        return loss_hard

                    loss_u_s1 = _unsup_loss(pred_u_s1, mask_u_w_cm1, probs_u_w_cm1, rel_w_cm1, valid_cm1, ignore_cm1)
                    loss_u_s2 = _unsup_loss(pred_u_s2, mask_u_w_cm2, probs_u_w_cm2, rel_w_cm2, valid_cm2, ignore_cm2)
                    loss_u = 0.5 * (loss_u_s1 + loss_u_s2)

                    # ---- Module 3: Intra-image local prototype contrastive regularization ----
                    if proto_contrast is not None:
                        lc_l = proto_contrast.forward_labeled(feat_x, mask_x)
                        lc_u1 = proto_contrast.forward_unlabeled(feat_u_s1, probs_u_w_cm1, ignore_cm1, pixel_weight=rel_w_cm1)
                        lc_u2 = proto_contrast.forward_unlabeled(feat_u_s2, probs_u_w_cm2, ignore_cm2, pixel_weight=rel_w_cm2)
                        loss_c = 0.5 * lc_l + 0.25 * (lc_u1 + lc_u2)
                    else:
                        loss_c = torch.tensor(0.0, device=device)

                    mask_ratio_val = (valid_orig.float().sum() / (ignore_mask != 255).float().sum().clamp(min=1.0)).item()

                loss = (loss_x + u_weight * loss_u) / (1.0 + u_weight) + proto_weight * loss_c

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_u.update(loss_u.item())
            total_loss_c.update(loss_c.item())
            total_mask_ratio.update(mask_ratio_val)

            iters = epoch * steps_per_epoch + i
            lr = cfg['lr'] * (1.0 - min(iters / total_iters, 0.999)) ** 0.9
            optimizer.param_groups[0]['lr'] = lr
            optimizer.param_groups[1]['lr'] = lr * cfg['lr_multi']

            # Update EMA Teacher
            if model_ema is not None:
                ema_ratio = min(1.0 - 1.0 / (iters + 1), cfg.get('ema_decay', 0.996))
                with torch.no_grad():
                    for p, p_ema in zip(model.parameters(), model_ema.parameters()):
                        p_ema.copy_(p_ema * ema_ratio + p.detach() * (1.0 - ema_ratio))
                    for b, b_ema in zip(model.buffers(), model_ema.buffers()):
                        b_ema.copy_(b_ema * ema_ratio + b.detach() * (1.0 - ema_ratio))

            if rank == 0 and writer is not None:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_u', loss_u.item(), iters)
                writer.add_scalar('train/loss_c', loss_c.item(), iters)
                writer.add_scalar('train/mask_ratio', mask_ratio_val, iters)
                if dyn_thresh is not None:
                    bg_th, fg_th = dyn_thresh.get_thresholds()
                    writer.add_scalar('train/tau_bg', bg_th, iters)
                    writer.add_scalar('train/tau_fg', fg_th, iters)

            log_interval = max(1, steps_per_epoch // 8)
            if (i % log_interval == 0) and (rank == 0):
                th_info = ''
                if dyn_thresh is not None:
                    bg_th, fg_th = dyn_thresh.get_thresholds()
                    th_info = f', tau_bg/fg: {bg_th:.3f}/{fg_th:.3f}'
                logger.info(
                    f'Iter {i:4d}/{steps_per_epoch} | LR: {lr:.7f} | '
                    f'Loss: {total_loss.avg:.4f} (x:{total_loss_x.avg:.4f}, u:{total_loss_u.avg:.4f}, '
                    f'c:{total_loss_c.avg:.4f}) | MaskRatio: {total_mask_ratio.avg:.3f}{th_info}'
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
                'previous_best': previous_best,
                'previous_best_ema': previous_best_ema,
                'best_epoch': best_epoch,
                'best_epoch_ema': best_epoch_ema,
                'val_student': res_stu,
            }
            if model_ema is not None:
                ckpt['model_ema'] = model_ema.state_dict()
                ckpt['val_ema'] = res_ema
            if dyn_thresh is not None:
                ckpt['dyn_thresh'] = dyn_thresh.state_dict()
            if proto_contrast is not None:
                ckpt['proto_contrast'] = proto_contrast.state_dict()

            torch.save(ckpt, latest_ckpt)
            if is_best:
                torch.save(ckpt, os.path.join(args.save_path, 'best.pth'))
            if is_best_ema:
                torch.save(ckpt, os.path.join(args.save_path, 'best_ema.pth'))

    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
