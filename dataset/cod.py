from copy import deepcopy
import math
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from dataset.transform import blur, hflip, normalize, obtain_cutmix_box


def _binarize_mask(mask_pil):
    """Convert COD grayscale ground-truth mask (0/255) into binary {0, 1} PIL image."""
    mask_np = np.array(mask_pil.convert('L'))
    mask_bin = (mask_np > 128).astype(np.uint8)
    return Image.fromarray(mask_bin)


def _cod_scale_crop(img, mask, size, scale_min=0.75, scale_max=1.0):
    """Context-preserving scale & crop tailored for COD.

    Unlike generic semantic segmentation's aggressive (0.5, 2.0) random scaling,
    camouflaged objects strongly rely on surrounding global context. Resizing to a
    base square slightly larger than or equal to `size` and cropping preserves the
    target and avoids empty-foreground crops.
    """
    if scale_min < 1.0 or scale_max > 1.0:
        scale = random.uniform(scale_min, scale_max)
        crop_side = max(int(round(size / scale)), size)
    else:
        crop_side = size

    img = img.resize((crop_side, crop_side), Image.BILINEAR)
    mask = mask.resize((crop_side, crop_side), Image.NEAREST)

    if crop_side > size:
        x = random.randint(0, crop_side - size)
        y = random.randint(0, crop_side - size)
        img = img.crop((x, y, x + size, y + size))
        mask = mask.crop((x, y, x + size, y + size))

    return img, mask


class CODSemiDataset(Dataset):
    """Semi-supervised Camouflaged Object Detection dataset compatible with UniMatch-V2.

    Supports:
    - 'train_l': labeled training images with binary {0, 1} GT masks.
    - 'train_u': unlabeled training images returning weak view + dual strong views + CutMix boxes.
    - 'val' / 'test': resized input image (multiple of 14 for DINOv2) paired with original-resolution
      binary GT mask for exact COD benchmark evaluation (S_alpha, E_phi, F_beta^w, MAE).
    """

    def __init__(
        self,
        root,
        mode,
        size=518,
        id_path=None,
        nsample=None,
        scale_min=0.75,
        eval_size=None,
    ):
        assert mode in ('train_l', 'train_u', 'val', 'test'), f'Unsupported mode: {mode}'
        assert id_path is not None, 'id_path must be specified for CODSemiDataset'
        self.root = root
        self.mode = mode
        self.size = size
        self.eval_size = eval_size if eval_size is not None else size
        self.scale_min = scale_min

        with open(id_path, 'r', encoding='utf-8') as f:
            self.ids = [line.strip() for line in f if line.strip()]

        if mode == 'train_l' and nsample is not None and nsample > len(self.ids):
            self.ids = self.ids * math.ceil(nsample / len(self.ids))
            self.ids = self.ids[:nsample]

    def _resolve_path(self, rel_path):
        if os.path.isabs(rel_path):
            return rel_path
        return os.path.join(self.root, rel_path)

    def __getitem__(self, item):
        line = self.ids[item]
        parts = line.split()
        img_rel = parts[0]
        img = Image.open(self._resolve_path(img_rel)).convert('RGB')

        if self.mode == 'train_u':
            mask = Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))
        else:
            if len(parts) < 2:
                raise ValueError(f'Expected "<img_path> <mask_path>" in {self.mode} split, got: {line}')
            mask_rel = parts[1]
            mask = _binarize_mask(Image.open(self._resolve_path(mask_rel)))

        if self.mode in ('val', 'test'):
            img_resized = img.resize((self.eval_size, self.eval_size), Image.BILINEAR)
            img_tensor = normalize(img_resized)
            gt_np = np.array(mask, dtype=np.uint8)
            return img_tensor, torch.from_numpy(gt_np), img_rel

        # Weak spatial augmentations shared across labeled and unlabeled branches
        img, mask = _cod_scale_crop(img, mask, self.size, scale_min=self.scale_min, scale_max=1.0)
        img, mask = hflip(img, mask, p=0.5)

        if self.mode == 'train_l':
            return normalize(img, mask)

        # Unlabeled branch: weak view + two strong photometric views + CutMix boxes
        img_w, img_s1, img_s2 = deepcopy(img), deepcopy(img), deepcopy(img)

        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(self.size, p=0.5)

        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = blur(img_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(self.size, p=0.5)

        ignore_mask = torch.zeros((self.size, self.size), dtype=torch.long)

        return (
            normalize(img_w),
            normalize(img_s1),
            normalize(img_s2),
            ignore_mask,
            cutmix_box1,
            cutmix_box2,
        )

    def __len__(self):
        return len(self.ids)
