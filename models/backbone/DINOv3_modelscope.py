import os.path
from pathlib import Path

import torch
from modelscope import AutoImageProcessor, AutoModel

class DINOv3(torch.nn.Module):
    def __init__(
        self,
        model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
        return_blocks=['block1', ],
        device='cuda',
        cache_root=None,
    ):
        super().__init__()
        self.device = device
        self.return_blocks = return_blocks or []  # return blocks idx
        self.return_blocks_idx = [int(block[5:]) for block in self.return_blocks]
        self.model_name = "facebook/dinov3-vits16-pretrain-lvd1689m"
        # Keep the optional ModelScope backend inside the same project-local
        # weights layout. Callers may pass Config.modelscope_cache_root.
        cache_dir = str(
            Path(cache_root).resolve()
            if cache_root is not None
            else Path(__file__).resolve().parents[2] / 'encoder_weights' / 'modelscope'
        )
        model_dir = os.path.join(cache_dir, self.model_name)
        try:
            self.processor = AutoImageProcessor.from_pretrained(model_dir, cache_dir=cache_dir)
            self.model = AutoModel.from_pretrained(
                model_dir,
                cache_dir=cache_dir,
                output_hidden_states=True,  # 启用多层输出
                device_map=self.device,
            )
        except:
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(
                self.model_name,
                output_hidden_states=True,  # 启用多层输出
                device_map=self.device,
            )
        self.model.eval()

    def hidden_state_to_feature_map(self, hidden_state):
        batch_size, num_tokens, hidden_dim = hidden_state.shape
        patch_size = int((num_tokens - 5) ** 0.5)  # 排除CLS token
        patch_tokens = hidden_state[:, 5:, :]  # 移除CLS token
        feature_map = patch_tokens.reshape(batch_size, patch_size, patch_size, hidden_dim)
        feature_map = feature_map.permute(0, 3, 1, 2)  # [batch, channels, height, width]
        cls_tokens = hidden_state[:, 0, :]
        return feature_map, cls_tokens
    def forward(self, x):
        with torch.inference_mode():
            outputs = self.model(x)
        all_hidden_states = outputs.hidden_states  # 长度为 num_layers + 1（包含embedding层）
        multi_scale_features = [self.hidden_state_to_feature_map(all_hidden_states[i])[0] for i in self.return_blocks_idx]
        multi_scale_features = {key:value for key, value in zip(self.return_blocks, multi_scale_features)}
        cls_tokens = self.hidden_state_to_feature_map(all_hidden_states[-1])[1]

        return multi_scale_features, cls_tokens


if __name__ == '__main__':
    # Test the model
    model = DINOv3()
    model.cuda()

    input_data = torch.rand((16, 3, 512, 512), dtype=torch.float32).cuda()
    patch_token, cls_token = model(input_data)
    patch_token = [patch_token[key] for key in patch_token.keys()]
    print(f"Feature map shape: {patch_token[0].shape}, CLS token shape: {cls_token.shape}")
