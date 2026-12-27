import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbone.dinov2 import DINOv2
from model.util.blocks import FeatureFusionBlock, _make_scratch
from model.util.cod_blocks import ASDCModule, DySample2D, FreqLKAFusionBlock, SGAFFFusionBlock


def _make_fusion_block(
    features,
    use_bn,
    size=None,
    use_freq_lka=False,
    use_sgaff=False,
    has_skip=True,
):
    if use_sgaff:
        cls = SGAFFFusionBlock
        is_custom = True
    elif use_freq_lka:
        cls = FreqLKAFusionBlock
        is_custom = True
    else:
        cls = FeatureFusionBlock
        is_custom = False

    kwargs = dict(
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )
    if is_custom:
        kwargs['has_skip'] = has_skip
    return cls(features, nn.ReLU(False), **kwargs)


class DPTHead(nn.Module):
    def __init__(
        self, 
        nclass,
        in_channels, 
        features=256, 
        use_bn=False, 
        out_channels=[256, 512, 1024, 1024],
        proj_dim=0,
        use_asdc=False,
        use_freq_lka=False,
        use_sgaff=False,
        use_dysample=False,
    ):
        super(DPTHead, self).__init__()
        self.use_asdc = use_asdc
        self.use_freq_lka = use_freq_lka
        self.use_sgaff = use_sgaff
        self.use_dysample = use_dysample
        
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in out_channels
        ])
        
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(
                in_channels=out_channels[0],
                out_channels=out_channels[0],
                kernel_size=4,
                stride=4,
                padding=0),
            nn.ConvTranspose2d(
                in_channels=out_channels[1],
                out_channels=out_channels[1],
                kernel_size=2,
                stride=2,
                padding=0),
            nn.Identity(),
            nn.Conv2d(
                in_channels=out_channels[3],
                out_channels=out_channels[3],
                kernel_size=3,
                stride=2,
                padding=1)
        ])
        
        self.scratch = _make_scratch(
            out_channels,
            features,
            groups=1,
            expand=False,
        )
        
        self.scratch.stem_transpose = None

        if use_asdc:
            self.asdc3 = ASDCModule(features)
            self.asdc4 = ASDCModule(features)
        
        self.scratch.refinenet1 = _make_fusion_block(
            features, use_bn, use_freq_lka=use_freq_lka, use_sgaff=use_sgaff, has_skip=True
        )
        self.scratch.refinenet2 = _make_fusion_block(
            features, use_bn, use_freq_lka=use_freq_lka, use_sgaff=use_sgaff, has_skip=True
        )
        self.scratch.refinenet3 = _make_fusion_block(
            features, use_bn, use_freq_lka=use_freq_lka, use_sgaff=use_sgaff, has_skip=True
        )
        self.scratch.refinenet4 = _make_fusion_block(
            features, use_bn, use_freq_lka=use_freq_lka, use_sgaff=use_sgaff, has_skip=False
        )

        self.scratch.output_conv = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(features, nclass, kernel_size=1, stride=1, padding=0)
        )

        self.upsample_head = None
        if use_dysample:
            self.upsample_head = DySample2D(features, scale=2, groups=4, dyscope=True)

        # Optional projection head (unused by default when proj_dim=0)
        self.proj_head = None
        if proj_dim and proj_dim > 0:
            self.proj_head = nn.Sequential(
                nn.Conv2d(features, features, kernel_size=1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
                nn.Conv2d(features, proj_dim, kernel_size=1, bias=True),
            )
    
    def forward(self, out_features, patch_h, patch_w, return_feat=False):
        out = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            
            out.append(x)
        
        layer_1, layer_2, layer_3, layer_4 = out
        
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        if self.use_asdc:
            layer_3_rn = self.asdc3(layer_3_rn)
            layer_4_rn = self.asdc4(layer_4_rn)
        
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])        
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)

        if self.use_dysample and self.upsample_head is not None:
            feat_hr = self.scratch.output_conv[1](self.scratch.output_conv[0](path_1))
            feat_up = self.upsample_head(feat_hr, target_size=(patch_h * 14, patch_w * 14))
            out = self.scratch.output_conv[2](feat_up)
        else:
            out = self.scratch.output_conv(path_1)

        if return_feat:
            feat = self.proj_head(path_1) if self.proj_head is not None else path_1
            return out, feat
        return out


class DPT(nn.Module):
    def __init__(
        self, 
        encoder_size='base', 
        nclass=21,
        features=128, 
        out_channels=[96, 192, 384, 768], 
        use_bn=False,
        proj_dim=0,
        use_asdc=False,
        use_freq_lka=False,
        use_sgaff=False,
        use_dysample=False,
    ):
        super(DPT, self).__init__()
        
        self.intermediate_layer_idx = {
            'small': [2, 5, 8, 11],
            'base': [2, 5, 8, 11], 
            'large': [4, 11, 17, 23], 
            'giant': [9, 19, 29, 39]
        }
        
        self.encoder_size = encoder_size
        self.backbone = DINOv2(model_name=encoder_size)
        
        self.head = DPTHead(
            nclass,
            self.backbone.embed_dim,
            features,
            use_bn,
            out_channels=out_channels,
            proj_dim=proj_dim,
            use_asdc=use_asdc,
            use_freq_lka=use_freq_lka,
            use_sgaff=use_sgaff,
            use_dysample=use_dysample,
        )
        
        self.binomial = torch.distributions.binomial.Binomial(probs=0.5)
        
    def lock_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
    
    def forward(self, x, comp_drop=False, return_feat=False):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        target_h, target_w = patch_h * 14, patch_w * 14
        
        features = self.backbone.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder_size]
        )
        
        if comp_drop:
            bs, dim = features[0].shape[0], features[0].shape[-1]
            
            dropout_mask1 = self.binomial.sample((bs // 2, dim)).to(x.device) * 2.0
            dropout_mask2 = 2.0 - dropout_mask1
            dropout_prob = 0.5
            num_kept = int(bs // 2 * (1 - dropout_prob))
            kept_indexes = torch.randperm(bs // 2, device=x.device)[:num_kept]
            dropout_mask1[kept_indexes, :] = 1.0
            dropout_mask2[kept_indexes, :] = 1.0
            
            dropout_mask = torch.cat((dropout_mask1, dropout_mask2))
            
            features = [feature * dropout_mask.unsqueeze(1) for feature in features]
            
        if return_feat:
            out, feat = self.head(features, patch_h, patch_w, return_feat=True)
            if out.shape[-2:] != (target_h, target_w):
                out = F.interpolate(out, (target_h, target_w), mode='bilinear', align_corners=True)
            return out, feat

        out = self.head(features, patch_h, patch_w, return_feat=False)
        if out.shape[-2:] != (target_h, target_w):
            out = F.interpolate(out, (target_h, target_w), mode='bilinear', align_corners=True)
        
        return out
