import torch
import torch.nn as nn
import torch.nn.functional as F
from models.backbone.DINOv3 import DINOv3
from models.backbone.ResNet import ResNet


def fuse_features(features, target_size=(32, 32), out_dim=512):
    # Resize to same spatial dimensions
    features_resize = []
    for feature in features:
        #feature = feature.permute(0, 3, 1, 2)
        feature_resize = F.interpolate(feature, size=target_size, mode='bilinear', align_corners=False)
        features_resize.append(feature_resize)

    # Concatenate and apply adaptive pooling
    fused = torch.cat(features_resize, dim=1)
    bs, c, h, w = fused.shape

    # Reshape for 1D pooling: [bs, h, w, c] -> [bs*h, w, c] -> pool -> [bs, h, out_dim, c]
    x = fused.permute(0, 2, 3, 1).reshape(-1, w, c)
    x = F.adaptive_avg_pool1d(x, out_dim).reshape(bs, h, w, out_dim)

    return x.permute(0, 3, 1, 2)  # [bs, out_dim, h, w]


class FeatureExtractor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.info = config
        self.target_size = config.target_size
        self.pri_dim = config.pri_dim
        self.aux_dim = config.aux_dim

        # Initialize models
        self.pri_backbone = DINOv3(
            model_name=config.pri_backbone_name,
            device=config.device,
            return_blocks=config.return_blocks_pri,
            weight_root=config.backbone_weight_root,
            allow_download=config.allow_backbone_download)
        self.aux_backbone = ResNet(
            model_name=config.aux_backbone_name,
            layers=config.return_layers_aux)
        self.aux_backbone.to(config.device)
        #print("Feature extractor loaded successfully")

    def forward(self, x):
        # Resize input
        x = F.interpolate(x, size=(512, 512), mode='bilinear', align_corners=False)

        with torch.no_grad():
            # SSL features (DINOv3)
            pri_pth, cls_token = self.pri_backbone(x)
            pri_pth = [pri_pth[key] for key in pri_pth.keys()]
            pri_pth = torch.stack(pri_pth, dim=0).mean(dim=0)
            #pri_pth = F.interpolate(pri_pth, self.target_size, mode='bilinear', align_corners=False)
            #pri_pth = fuse_features(pri_pth, self.target_size, out_dim=self.pri_dim)

            # SL features (ResNet)
            aux_pth = self.aux_backbone(x)
            aux_pth = [aux_pth[key] for key in aux_pth.keys()]
            aux_pth = fuse_features(aux_pth, self.target_size, self.aux_dim)

            # Concatenate features
            pth = torch.cat([pri_pth, aux_pth], dim=1)

        return {'patch_token': pth, 'cls_token': cls_token}
