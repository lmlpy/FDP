import os
import sys

import torch
import torch.nn as nn
import torchvision.models as models
import timm
from safetensors.torch import load_file
current_dir = os.path.dirname(os.path.abspath(__file__))
target_path = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, target_path)

from Configs import Config
config = Config()

class DINOv3(nn.Module):
    def __init__(self, model_name: str, device: str = "cuda", return_blocks: list = None) -> None:
        super().__init__()
        self.device_name = device if torch.cuda.is_available() else "cpu"
        self.return_blocks = return_blocks or []  # return blocks idx
        self.return_blocks_idx = [int(block[5:])-1 for block in self.return_blocks]
        self.model = timm.create_model(
            model_name,
            pretrained=config.allow_backbone_download,
            num_classes=0,
            features_only=True,
            out_indices=self.return_blocks_idx if self.return_blocks_idx else None,
        )
        state_dict = load_file(f"{config.backbone_weight_root}/{model_name.split('_')[1]}.safetensors")
        state_dict = {'model.'+key: value for key, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        self.model.to(self.device_name)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor):
        x = x.to(self.device_name, non_blocking=True)
        # 返回指定blocks的patch tokens
        pth_token = self.model(x)
        # 对每个block的输出进行归一化
        #print([pi.shape for pi in features])
        pth_token = {key:value for key, value in zip(self.return_blocks, pth_token)}
        cls_token = torch.stack([pth_token[key] for key in pth_token.keys()], dim=0)
        cls_token = cls_token.mean(dim=0)
        cls_token = cls_token.view(cls_token.shape[0], cls_token.shape[1], -1)
        cls_token = cls_token.mean(dim=-1)

        return pth_token, cls_token

if __name__ == "__main__":
    device= "cuda"
    target_blocks = [f'block{i}' for i in [4, 5, 6, 7]]
    model = DINOv3("vit_base_patch16_dinov3.lvd1689m", device=device, return_blocks=target_blocks)
    input = torch.rand(1, 3, 512, 512).to(device)
    output = model(input)
    print(output.keys())
    print([output[key].shape for key in output.keys()])
