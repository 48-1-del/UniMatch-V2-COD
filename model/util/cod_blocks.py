"""Chapter 4 COD Decoder Architectural Modules (Arrangement A) built on UniMatch-V2.

All modules are derived from established non-COD dense prediction / vision modules
and adapted cleanly into DPTHead with zero/identity-safe residual initialization:

1. ASDCModule (Module 1: Anisotropic Strip & Dilated Context Module):
   - Inspired by Strip Pooling (Hou et al., CVPR 2020) and ASPP (Chen et al., ECCV 2018).
   - Enhances deep ViT bottleneck projections (`layer_3_rn`, `layer_4_rn`) with
     parallel local 1x1, dilated depthwise-separable (d=2, 4), and horizontal/vertical
     1D strip pooling branches via a zero-initialized residual projection.

2. FreqLKAFusionBlock (Module 2a: Replaces vanilla FeatureFusionBlock in DPTHead):
   - Upgrades `ResidualConvUnit` to `LKAResidualUnit` using decomposed Large Kernel
     Attention (VAN / LKA, Guo et al., CVMJ 2023: 5x5 DWConv -> 5x5 d=3 DWConv -> 1x1).
   - Replaces naive `output + res` addition with `FreqFusion`-inspired (Chen et al.,
     CVPR 2024) spatially adaptive low-pass smoothing on deep semantics (ALPF),
     adaptive high-pass boundary extraction on shallow skip features (AHPF), and
     a semantic spatial background gate via zero-initialized residual injection.

3. DySample2D (Module 2b: Dynamic Content-Aware Upsampling Head):
   - Adapts DySample (Liu et al., ICCV 2023) to replace the fixed bilinear resize
     after `output_conv` with learned sub-pixel point resampling at feature level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Pick the largest GroupNorm group count <= max_groups dividing channels."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class ASDCModule(nn.Module):
    """Module 1: Anisotropic Strip & Dilated Context Module (CVPR 2020 + ASPP).

    Refines deep DPT projection maps (`layer_3_rn`, `layer_4_rn`) with multi-scale
    dilated depthwise context and orthogonal 1D strip pooling, protected by a
    zero-initialized residual projection (`out = x + res_proj(fused)`).
    Uses GroupNorm by default to avoid SyncBatchNorm stats contamination under
    small micro-batches and UniMatch-V2 `comp_drop` dual-mode forwards.
    """

    def __init__(self, channels: int, norm_layer=None):
        super().__init__()
        mid_channels = max(16, channels // 4)
        mk_norm = _make_gn if norm_layer is None else norm_layer

        self.branch_local = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_d2 = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=2, dilation=2,
                groups=channels, bias=False,
            ),
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_d4 = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=4, dilation=4,
                groups=channels, bias=False,
            ),
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.strip_h_conv = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=(3, 1), padding=(1, 0), bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.strip_v_conv = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.strip_fuse = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            mk_norm(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 4, channels, kernel_size=1, bias=False),
            mk_norm(channels),
            nn.ReLU(inplace=True),
        )

        self.res_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]

        b1 = self.branch_local(x)
        b2 = self.branch_d2(x)
        b3 = self.branch_d4(x)

        s_h = F.adaptive_avg_pool2d(x, (None, 1))
        s_h = F.interpolate(self.strip_h_conv(s_h), size=(h, w), mode='bilinear', align_corners=True)

        s_v = F.adaptive_avg_pool2d(x, (1, None))
        s_v = F.interpolate(self.strip_v_conv(s_v), size=(h, w), mode='bilinear', align_corners=True)

        b4 = self.strip_fuse(s_h + s_v)

        fused = self.fuse(torch.cat([b1, b2, b3, b4], dim=1))
        return x + self.res_proj(fused)


class LKAResidualUnit(nn.Module):
    """Residual unit upgraded with Large Kernel Attention (VAN / LKA, CVMJ 2023).

    Decomposes large-receptive-field spatial attention into:
      5x5 DWConv -> 5x5 Dilated (d=3) DWConv -> 1x1 PWConv
    yielding a 17x17 effective receptive field with minimal parameter overhead and
    zero-initialized attention injection (`u + lka_proj(u * attn)`).
    """

    def __init__(self, features: int, activation: nn.Module, bn: bool = False):
        super().__init__()
        self.bn = bn
        self.activation = activation

        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        if self.bn:
            self.bn1 = _make_gn(features)
            self.bn2 = _make_gn(features)

        self.dw_local = nn.Conv2d(
            features, features, kernel_size=5, padding=2, groups=features, bias=False
        )
        self.dw_dilated = nn.Conv2d(
            features, features, kernel_size=5, padding=6, dilation=3, groups=features, bias=False
        )
        self.pw_attn = nn.Conv2d(features, features, kernel_size=1, bias=True)
        self.lka_proj = nn.Conv2d(features, features, kernel_size=1, bias=True)
        nn.init.zeros_(self.lka_proj.weight)
        nn.init.zeros_(self.lka_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.activation(x))
        if self.bn:
            out = self.bn1(out)

        attn = self.pw_attn(self.dw_dilated(self.dw_local(out)))
        out = out + self.lka_proj(out * attn)

        out = self.conv2(self.activation(out))
        if self.bn:
            out = self.bn2(out)

        return out + x


def _apply_spatial_3x3_kernel(feat: torch.Tensor, kernel_weights: torch.Tensor) -> torch.Tensor:
    """Apply spatially varying 3x3 kernels `[B, 9, H, W]` cleanly over `[B, C, H, W]`."""
    b, c, h, w = feat.shape
    patches = F.unfold(feat, kernel_size=3, padding=1).view(b, c, 9, h, w)
    return (patches * kernel_weights.unsqueeze(1)).sum(dim=2)


class FreqLKAFusionBlock(nn.Module):
    """Module 2a: Frequency-Aware & LKA Decoder Fusion Block replacing FeatureFusionBlock.

    Combines:
    - `LKAResidualUnit` on both skip refinement and post-fusion output;
    - Adaptive Low-Pass Filtering (`ALPF`) on deep semantic features to reduce
      intra-object fragmentation;
    - Adaptive High-Pass Boundary Extraction (`AHPF`) + Semantic Spatial Gate on
      shallow skip features to emphasize camouflaged edges while suppressing
      background texture clutter, injected via zero-initialized projection.
    """

    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = True,
        size=None,
        has_skip: bool = True,
    ):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        self.size = size
        self.has_skip = has_skip

        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True)

        hid = max(16, features // 2)
        self.alpf_gen = nn.Sequential(
            nn.Conv2d(features, hid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hid),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, 9, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.alpf_gen[-1].weight)
        with torch.no_grad():
            self.alpf_gen[-1].bias.copy_(
                torch.tensor([0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
            )

        if has_skip:
            self.resConfUnit1 = LKAResidualUnit(features, activation, bn)
            self.ahpf_gen = nn.Sequential(
                nn.Conv2d(features * 2, hid, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hid),
                nn.ReLU(inplace=True),
                nn.Conv2d(hid, 9, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.ahpf_gen[-1].weight)
            nn.init.zeros_(self.ahpf_gen[-1].bias)

            self.sem_gate = nn.Sequential(
                nn.Conv2d(features * 2, hid, kernel_size=1, bias=False),
                nn.BatchNorm2d(hid),
                nn.ReLU(inplace=True),
                nn.Conv2d(hid, 1, kernel_size=1, bias=True),
            )
            self.hp_proj = nn.Conv2d(features, features, kernel_size=1, bias=True)
            nn.init.zeros_(self.hp_proj.weight)
            nn.init.zeros_(self.hp_proj.bias)

        self.resConfUnit2 = LKAResidualUnit(features, activation, bn)

    def forward(self, *xs, size=None) -> torch.Tensor:
        output = xs[0]
        k_lp = F.softmax(self.alpf_gen(output), dim=1)
        out_lp = _apply_spatial_3x3_kernel(output, k_lp)

        if len(xs) == 2:
            if not self.has_skip:
                raise RuntimeError('FreqLKAFusionBlock received 2 inputs but has_skip=False')
            res = self.resConfUnit1(xs[1])
            cat_feat = torch.cat([out_lp, res], dim=1)

            k_hp_base = F.softmax(self.ahpf_gen(cat_feat), dim=1)
            res_lp = _apply_spatial_3x3_kernel(res, k_hp_base)
            res_hp = res - res_lp

            gate = torch.sigmoid(self.sem_gate(cat_feat))
            output = out_lp + res + self.hp_proj(gate * res_hp)
        else:
            output = out_lp

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {'scale_factor': 2}
        elif size is None:
            modifier = {'size': self.size}
        else:
            modifier = {'size': size}

        output = F.interpolate(output, **modifier, mode='bilinear', align_corners=self.align_corners)
        output = self.out_conv(output)
        return output


class SGAFFFusionBlock(nn.Module):
    """Route B Module 2a: Semantic-Gated Attentional Feature Fusion Block.

    Replaces vanilla DPT FeatureFusionBlock without FFT/unfold overhead or overlap
    with Chapter 3 frequency/edge priors. Combines three non-COD dense prediction blocks:
    - `LKAResidualUnit` (VAN / LKA, CVMJ 2023) for large-receptive-field refinement;
    - Semantic Spatial Attention Gate (Attention U-Net, MIDL 2018) suppressing shallow
      background clutter textures using top-down semantics;
    - Multi-Scale Channel Attention Fusion (AFF / MS-CAM, WACV 2021) injected around
      the baseline skip addition `base = output + res` via a zero-initialized `fuse_proj`
      (`output = base + fuse_proj(refined - base)`), guaranteeing exact step-0 identity
      with vanilla `FeatureFusionBlock` and GroupNorm invariance across `comp_drop`.
    """

    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = True,
        size=None,
        has_skip: bool = True,
    ):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        self.size = size
        self.has_skip = has_skip
        self.capture_maps = False
        self.last_gate = None
        self.last_aff = None

        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True)

        if has_skip:
            self.resConfUnit1 = LKAResidualUnit(features, activation, bn)
            hid = max(16, features // 2)
            self.gate_x = nn.Sequential(
                nn.Conv2d(features, hid, kernel_size=1, bias=False),
                _make_gn(hid),
            )
            self.gate_y = nn.Sequential(
                nn.Conv2d(features, hid, kernel_size=1, bias=False),
                _make_gn(hid),
            )
            self.gate_psi = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Conv2d(hid, 1, kernel_size=1, bias=True),
            )
            nn.init.normal_(self.gate_psi[-1].weight, std=0.01)
            nn.init.constant_(self.gate_psi[-1].bias, 0.0)

            mid = max(16, features // 4)
            self.local_att = nn.Sequential(
                nn.Conv2d(features, mid, kernel_size=1, bias=False),
                _make_gn(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, features, kernel_size=1, bias=True),
            )
            self.global_att = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(features, mid, kernel_size=1, bias=False),
                _make_gn(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, features, kernel_size=1, bias=True),
            )
            nn.init.normal_(self.local_att[-1].weight, std=0.01)
            nn.init.zeros_(self.local_att[-1].bias)
            nn.init.normal_(self.global_att[-1].weight, std=0.01)
            nn.init.zeros_(self.global_att[-1].bias)

            self.fuse_proj = nn.Conv2d(features, features, kernel_size=1, bias=True)
            nn.init.zeros_(self.fuse_proj.weight)
            nn.init.zeros_(self.fuse_proj.bias)

        self.resConfUnit2 = LKAResidualUnit(features, activation, bn)

    def forward(self, *xs, size=None) -> torch.Tensor:
        output = xs[0]
        if len(xs) == 2:
            if not self.has_skip:
                raise RuntimeError('SGAFFFusionBlock received 2 inputs but has_skip=False')
            res = self.resConfUnit1(xs[1])
            base = output + res
            psi = torch.sigmoid(self.gate_psi(self.gate_x(output) + self.gate_y(res)))
            res_gated = res * psi

            z = output + res_gated
            aff_w = torch.sigmoid(self.local_att(z) + self.global_att(z))
            if self.capture_maps:
                self.last_gate = psi.detach()
                self.last_aff = aff_w.mean(dim=1, keepdim=True).detach()
            refined = 2.0 * aff_w * output + 2.0 * (1.0 - aff_w) * res_gated
            output = base + self.fuse_proj(refined - base)

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {'scale_factor': 2}
        elif size is None:
            modifier = {'size': self.size}
        else:
            modifier = {'size': size}

        output = F.interpolate(output, **modifier, mode='bilinear', align_corners=self.align_corners)
        output = self.out_conv(output)
        return output


class DySample2D(nn.Module):
    """Module 2b: Content-Aware Dynamic Point Sampling Upsampler (ICCV 2023).

    Predicts sub-pixel dynamic sampling offsets over grouped feature channels and
    resamples directly to `target_size` via `F.grid_sample` (align_corners=False).
    Zero-initialized offsets guarantee exact equivalence to bilinear feature
    upsampling at step 0 while maintaining non-zero offset gradients from step 1.
    """

    def __init__(self, in_channels: int, scale: int = 2, groups: int = 4, dyscope: bool = True):
        super().__init__()
        if in_channels % groups != 0:
            raise ValueError(f'in_channels ({in_channels}) must be divisible by groups ({groups})')
        self.in_channels = in_channels
        self.scale = scale
        self.groups = groups
        self.dyscope = dyscope

        out_ch = 2 * groups * (scale ** 2)
        self.offset = nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=True)
            nn.init.zeros_(self.scope.weight)
            nn.init.zeros_(self.scope.bias)

    @staticmethod
    def _build_base_grid(h: int, w: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, dtype=dtype, device=device)
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, dtype=dtype, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        return torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # [1, H, W, 2]

    def forward(self, x: torch.Tensor, target_size=None) -> torch.Tensor:
        b, c, h_in, w_in = x.shape
        if target_size is None:
            h_out, w_out = h_in * self.scale, w_in * self.scale
        else:
            h_out, w_out = int(target_size[0]), int(target_size[1])

        if self.dyscope:
            disp = self.offset(x) * (self.scope(x).sigmoid() * 0.5)
        else:
            disp = self.offset(x) * 0.25

        # Pixel-shuffle offset field from [B, 2*g*s^2, H_in, W_in] -> [B*g, 2, s*H_in, s*W_in]
        disp = F.pixel_shuffle(disp, self.scale)
        disp = disp.reshape(b * self.groups, 2, h_in * self.scale, w_in * self.scale)
        if disp.shape[-2:] != (h_out, w_out):
            disp = F.interpolate(disp, size=(h_out, w_out), mode='bilinear', align_corners=False)

        # Normalize offset magnitude cleanly wrt input resolution (1.0 offset ~= 0.5 input px)
        disp_norm = torch.stack(
            [disp[:, 0] / float(w_in), disp[:, 1] / float(h_in)], dim=-1
        )  # [B*g, H_out, W_out, 2]

        base_grid = self._build_base_grid(h_out, w_out, x.dtype, x.device)
        coords = base_grid + disp_norm

        x_grouped = x.reshape(b * self.groups, c // self.groups, h_in, w_in)
        sampled = F.grid_sample(
            x_grouped, coords, mode='bilinear', align_corners=False, padding_mode='border'
        )
        return sampled.reshape(b, c, h_out, w_out)
