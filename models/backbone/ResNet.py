
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet50_Weights, Wide_ResNet50_2_Weights

class ResNet(nn.Module):
    def __init__(self, model_name, layers=['layer1', 'layer2', 'layer3', 'layer4']):
        super().__init__()
        # load pre-trained weights
        if model_name == 'Resnet18':
            self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        elif model_name == 'Resnet50':
            self.model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        elif model_name == 'Wideresnet50':
            self.model = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        self.layers_name = layers
        self.layers_idx = [int(layer[5:]) for layer in self.layers_name]

        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool
        self.total_layers = nn.ModuleList([self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4])
        self.layers = nn.ModuleList([])
        for idx in range(max(self.layers_idx)):
            self.layers.append(self.total_layers[idx])
        del self.model
        del self.total_layers

    @torch.inference_mode()
    def forward(self, x):
        features = {}

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        for idx, (layer, target_layer_idx) in enumerate(zip(self.layers, self.layers_idx)):
            x = layer(x)
            if idx+1 == target_layer_idx:
                features[f"layer{target_layer_idx}"] = x
        return features

if __name__ == "__main__":
    device= "cuda"
    model_name = "Resnet18"
    target_layers = ["layer1", "layer2", "layer3", "layer4"]
    model = ResNet(model_name=model_name, layers=target_layers).to(device)
    inp = torch.randn(1, 3, 512, 512).to(device)
    out = model(inp)
    print([out[key].shape for key in out.keys()])