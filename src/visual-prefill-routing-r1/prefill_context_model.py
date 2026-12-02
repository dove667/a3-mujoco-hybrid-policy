"""Classify initial occupancy using full RGB context and a frozen local expert."""

import torch
from torch import nn

from fit_source import make_model as make_local

ARCHITECTURE = "public-prefill-context4-r1"
CLASSES = ("empty", "left_five", "right_five", "other")


class PrefillContextModel(nn.Module):
    def __init__(self, local_weights=None):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.local = make_local().eval()
        if local_weights is not None:
            self.local.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
        self.local.requires_grad_(False)
        self.context = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
            nn.Linear(768, 64), nn.LayerNorm(64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(67, 32), nn.ReLU(), nn.Linear(32, 4))

    def train(self, mode=True):
        super().train(mode)
        self.local.eval()
        return self

    def forward(self, full_rgb, target_crop):
        with torch.no_grad():
            local_logits = self.local(target_crop).clamp(-12, 12) / 6
        return self.head(torch.cat((self.context(full_rgb), local_logits), dim=-1))
