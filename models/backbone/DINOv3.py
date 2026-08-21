from pathlib import Path

import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file

class DINOv3(nn.Module):
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        return_blocks: list = None,
        weight_root: str = None,
        allow_download: bool = False,
    ) -> None:
        super().__init__()
        self.device_name = device if torch.cuda.is_available() else "cpu"
        self.return_blocks = return_blocks or []  # return blocks idx
        self.return_blocks_idx = [int(block[5:])-1 for block in self.return_blocks]
        default_weight_root = Path(__file__).resolve().parents[2] / 'encoder_weights'
        weight_root = Path(weight_root) if weight_root else default_weight_root
        weight_path = weight_root / f"{model_name.split('_')[1]}.safetensors"
        use_remote_weights = allow_download and not weight_path.is_file()
        self.model = timm.create_model(
            model_name,
            pretrained=use_remote_weights,
            num_classes=0,
            features_only=True,
            out_indices=self.return_blocks_idx if self.return_blocks_idx else None,
        )
        if weight_path.is_file():
            self._load_local_weights(weight_path)
        elif not use_remote_weights:
            raise FileNotFoundError(
                f"DINOv3 weights not found at '{weight_path}'. "
                "Place the safetensors file there or set "
                "DEFAULT_ALLOW_BACKBONE_DOWNLOAD=True in Configs.py."
            )
        self.model.eval()
        self.model.to(self.device_name)

    def _load_local_weights(self, weight_path: Path):
        state_dict = load_file(str(weight_path))
        candidates = [state_dict, {'model.' + key: value for key, value in state_dict.items()}]
        model_keys = set(self.model.state_dict())
        state_dict = max(candidates, key=lambda item: len(model_keys.intersection(item)))
        matched_keys = model_keys.intersection(state_dict)
        if not matched_keys:
            raise RuntimeError(f"No weights from '{weight_path}' match the timm model")
        self.model.load_state_dict(state_dict, strict=False)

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
