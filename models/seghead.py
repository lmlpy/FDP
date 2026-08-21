import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.tools import l2_normalize

class TCseghead(nn.Module):
    def __init__(self, in_channels=1024, hidden_dim=384, out_channels=1):
        super().__init__()
        self.adjust_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_adjust = nn.BatchNorm2d(hidden_dim)

        # Tconv for upsampling
        self.deconv1 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1, bias=False)
        self.deconv2 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1, bias=False)

        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)

        # Final seg mask
        self.final_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

        self.relu = nn.ReLU(inplace=False)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def compute_residual(self, en, de):
        en_norm, de_norm = l2_normalize(en), l2_normalize(de)
        # Cosine similarity residual
        residual = -1 * en_norm * de_norm
        # Anomaly map from channel-wise aggregation
        #S = - residual.sum(dim=1, keepdim=True)
        S = - residual.sum(dim=1, keepdim=True)
        # Enhanced residual using anomaly map
        hybrid_residual = (S - 1).repeat(1, en.shape[1], 1, 1) * (en_norm * de_norm)

        return hybrid_residual

    def forward(self, en, de, images=None):
        # Compute residuals
        hybrid_residual = self.compute_residual(en, de)

        x = self.adjust_conv(hybrid_residual)
        x = self.relu(self.bn_adjust(x))
        # Upsampling
        x = self.relu(self.bn1(self.deconv1(x)))
        x = self.relu(self.bn2(self.deconv2(x)))
        # Final mask
        mask = self.final_conv(x).sigmoid()

        return mask
