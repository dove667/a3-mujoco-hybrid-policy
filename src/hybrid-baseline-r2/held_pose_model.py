"""Estimate payload pose from public proprioception with an optional RGB branch."""

import torch
from held_pose_data import FEATURE_SIZE
from torch import nn
from torch.nn import functional as F

POSITION_SCALE = .02


class HeldPoseModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in {"proprio", "rgb"}:
            raise ValueError("Unknown held-pose input mode")
        self.mode = mode
        self.register_buffer("feature_mean", torch.zeros(FEATURE_SIZE))
        self.register_buffer("feature_scale", torch.ones(FEATURE_SIZE))
        self.rgb = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(), nn.Linear(48 * 8 * 8, 64), nn.ReLU(),
        )
        self.pose = nn.Sequential(nn.Linear(FEATURE_SIZE + 64, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 9))

    def forward(self, features, images=None):
        if features.shape[-1] != FEATURE_SIZE:
            raise ValueError("Expected the public feature contract")
        normalized = (features - self.feature_mean) / self.feature_scale
        if self.mode == "rgb":
            if images is None:
                raise ValueError("RGB mode requires public camera images")
            visual = self.rgb(images)
        else:
            visual = normalized.new_zeros((len(normalized), 64))
        return self.pose(torch.cat((normalized, visual), 1))


def rotation_targets(rotation):
    return rotation.transpose(-1, -2)[..., :2, :].flatten(-2)


def decode_pose(output):
    first = F.normalize(output[..., 3:6], dim=-1, eps=1e-6)
    second = output[..., 6:9] - (first * output[..., 6:9]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-6)
    third = torch.linalg.cross(first, second, dim=-1)
    rotation = torch.stack((first, second, third), -1)
    return output[..., :3] * POSITION_SCALE, rotation


def pose_loss(output, centers, rotations):
    return F.mse_loss(output[:, :3], centers / POSITION_SCALE) + F.mse_loss(output[:, 3:], rotation_targets(rotations))


def corner_error(centers, rotations, actual_centers, actual_rotations, half_sizes):
    translation = ((centers - actual_centers) ** 2).sum(-1)
    orientation = ((rotations - actual_rotations) ** 2).sum(-2)
    return (translation + (orientation * half_sizes ** 2).sum(-1)).clamp_min(0).sqrt()
