#!/usr/bin/env python3
"""Generate reproducible semi-supervised COD train/val/test split files.

Expected standard COD dataset directory layout (same as SINet-V2 / SRFNet / CamoTeacher):
    <data_root>/
      TrainDataset/
        Imgs/   (4,040 images: 1,000 CAMO-Train + 3,040 COD10K-Train)
        GT/     (4,040 binary masks)
      TestDataset/
        CAMO/
          Imgs/
          GT/
        COD10K/
          Imgs/
          GT/
        NC4K/
          Imgs/
          GT/
        CHAMELEON/   (optional)
          Imgs/
          GT/

Usage:
    python tools/prepare_cod_splits.py --data-root /path/to/COD_Dataset --out-dir splits/cod --seed 42
"""

import argparse
import os
import random
from pathlib import Path

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def collect_pairs(data_root: Path, img_dir: Path, gt_dir: Path):
    if not img_dir.is_dir() or not gt_dir.is_dir():
        return []

    gt_map = {}
    for p in sorted(gt_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            gt_map[p.stem] = p

    pairs = []
    missing = 0
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            gt_p = gt_map.get(p.stem)
            if gt_p is None:
                missing += 1
                continue
            rel_img = p.relative_to(data_root).as_posix()
            rel_gt = gt_p.relative_to(data_root).as_posix()
            pairs.append((rel_img, rel_gt))

    if missing > 0:
        print(f'[WARN] {img_dir}: skipped {missing} images without matching GT mask.')
    return pairs


def write_list(path: Path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for rel_img, rel_gt in pairs:
            f.write(f'{rel_img} {rel_gt}\n')


def stratified_split(pairs, ratio: float, seed: int):
    """Stratify by dataset prefix (CAMO vs COD10K) when present so each ratio preserves composition."""
    rng = random.Random(seed)
    groups = {}
    for pair in pairs:
        fname = Path(pair[0]).name.lower()
        if 'camo' in fname:
            key = 'camo'
        elif 'cod10k' in fname:
            key = 'cod10k'
        else:
            key = 'other'
        groups.setdefault(key, []).append(pair)

    labeled, unlabeled = [], []
    for key in sorted(groups.keys()):
        items = list(groups[key])
        rng.shuffle(items)
        n_lb = max(1, int(round(len(items) * ratio)))
        labeled.extend(items[:n_lb])
        unlabeled.extend(items[n_lb:])

    labeled.sort()
    unlabeled.sort()
    return labeled, unlabeled


def main():
    parser = argparse.ArgumentParser(description='Prepare reproducible semi-supervised COD splits')
    parser.add_argument('--data-root', type=str, required=True, help='Root directory containing TrainDataset & TestDataset')
    parser.add_argument('--out-dir', type=str, default='splits/cod', help='Output split directory')
    parser.add_argument('--train-img-subdir', type=str, default='TrainDataset/Imgs')
    parser.add_argument('--train-gt-subdir', type=str, default='TrainDataset/GT')
    parser.add_argument('--test-subdir', type=str, default='TestDataset')
    parser.add_argument('--val-dataset', type=str, default='CAMO', choices=['CAMO', 'COD10K', 'NC4K'],
                        help='Which test dataset to use as validation split during training (default: CAMO for fast epoch eval)')
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.01, 0.05, 0.10, 0.20, 0.30],
                        help='Labeled data ratios to generate')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir)

    train_pairs = collect_pairs(
        data_root,
        data_root / args.train_img_subdir,
        data_root / args.train_gt_subdir,
    )
    if not train_pairs:
        raise FileNotFoundError(
            f'No training pairs found under {data_root / args.train_img_subdir} and {data_root / args.train_gt_subdir}'
        )

    print(f'[INFO] Found {len(train_pairs)} training pairs.')
    write_list(out_dir / 'all' / 'labeled.txt', train_pairs)

    for ratio in args.ratios:
        pct = int(round(ratio * 100))
        tag = f'{pct}p'
        labeled, unlabeled = stratified_split(train_pairs, ratio, args.seed)
        write_list(out_dir / tag / 'labeled.txt', labeled)
        write_list(out_dir / tag / 'unlabeled.txt', unlabeled)
        print(f'[INFO] Split {tag} (seed={args.seed}): {len(labeled)} labeled, {len(unlabeled)} unlabeled')

    # Generate test lists
    test_root = data_root / args.test_subdir
    for ds_name in ['CAMO', 'COD10K', 'NC4K', 'CHAMELEON']:
        ds_dir = test_root / ds_name
        pairs = collect_pairs(data_root, ds_dir / 'Imgs', ds_dir / 'GT')
        if pairs:
            write_list(out_dir / f'test_{ds_name.lower()}.txt', pairs)
            print(f'[INFO] Test split {ds_name}: {len(pairs)} images -> {out_dir / f"test_{ds_name.lower()}.txt"}')
            if ds_name == args.val_dataset:
                write_list(out_dir / 'val.txt', pairs)
                print(f'[INFO] Default val split set to {ds_name} -> {out_dir / "val.txt"}')


if __name__ == '__main__':
    main()
