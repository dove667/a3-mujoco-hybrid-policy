"""Ordinal valid-cookie count from a public RGB target crop."""

import torch
from torch import nn


class TargetCountModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 20),
        )

    def forward(self, images):
        return self.network(images)


def ordinal_targets(counts):
    return (torch.arange(20, device=counts.device)[None] < counts[:, None]).float()
