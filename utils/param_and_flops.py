import time

import torch
import torch.nn as nn
from thop import profile, clever_format

from models.FDP import FDP
from models.Encoder import FeatureExtractor
from models.seghead import TCseghead
from Configs import Config
from utils.tools import l2_normalize

config = Config()

class Model(nn.Module):
    def __init__(self, encoder, fdp, seghead):
        super().__init__()
        self.encoder = encoder
        self.fdp = fdp
        self.seghead = seghead

    def forward(self, x):
        outs = self.encoder(x)
        features, cls_token = outs['patch_token'], outs['cls_token']
        en, de = self.fdp(features, cls_token)
        en, de = l2_normalize(en).detach(), l2_normalize(de).detach()
        pred_mask = self.seghead(en=en, de=de)
        return pred_mask


def main():
    encoder = FeatureExtractor(config)
    encoder.eval()
    prototype_bank = torch.rand(config.mk, config.pri_dim + config.aux_dim + config.pri_dim).to(config.device)
    fdp = FDP(config, prototype_bank)
    fdp.eval()
    seghead = TCseghead(in_channels=config.pri_dim + config.aux_dim,)
    seghead.eval()
    model = Model(encoder, fdp, seghead)
    model.to(config.device)
    model.eval()
    # Param and FLOPs
    input_tensor = torch.randn(1, 3, 512, 512).to(config.device)
    flops, params = profile(model, inputs=(input_tensor,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")
    print(f"参数量: {params}, 计算量: {flops}")


if __name__ == "__main__":
    main()