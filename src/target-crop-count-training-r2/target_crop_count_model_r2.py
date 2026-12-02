"""Count one target's contents from either a full frame or public rectified crop."""

from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "single_target_spatial_count_cnn_deterministic_v2"


class TargetCropCount(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        previous = 3
        for channels in [16, 32, 64, 64]:
            layers.extend([nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                           nn.GroupNorm(4, channels), nn.GELU()])
            previous = channels
        self.encoder = nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * 4 * 3, 128), nn.GELU(), nn.Linear(128, 21))

    def forward(self, images):
        return self.head(self.encoder(images))


def ordinal_count_loss(logits, labels):
    probabilities = logits.softmax(-1)
    target_cdf = F.one_hot(labels, 21).float().cumsum(-1)
    return F.cross_entropy(logits, labels) + (
        probabilities.cumsum(-1) - target_cdf).square().mean()
