"""Discrete geometry counts; release and settling are separate decisions."""

import torch
from torch import nn


class GeometryCountDistribution(nn.Module):
    """Predict two per-target count distributions using public RGB features."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(65, 64), nn.ReLU(), nn.Linear(64, 42))

    def forward(self, features):
        return self.layers(features).reshape(-1, 2, 21)


@torch.inference_mode()
def summarize_distribution(logits):
    probability = logits.softmax(-1)
    counts = torch.arange(21, device=logits.device, dtype=logits.dtype)
    confidence, modal_count = probability.max(-1)
    return {
        "probability": probability,
        "expected_count": (probability * counts).sum(-1),
        "modal_count": modal_count,
        "modal_probability": confidence,
    }
