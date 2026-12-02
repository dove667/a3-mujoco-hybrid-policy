"""Public-CAD patches for initial small-target slot occupancy."""
import cv2
import numpy as np
import torch
from source_slot_patches import SourceSlotSampler
from torch import nn


class TargetSlotSampler:
    """Project ten nominal slots around a publicly estimated target pose."""

    def __init__(self, config):
        self.projection = SourceSlotSampler(config)
        self.slots = np.asarray(config.cookie_transfer.target_slots_local_m)
        self.top_z = (config.cookie_transfer.cookie_model_z_m
                      + config.cookie_transfer.cookie_half_size_m[2])
        self.x, self.y = np.meshgrid(np.linspace(-.027, .027, 32),
                                    np.linspace(-.010, .010, 24))

    def sample(self, image, center, yaw):
        image, center = np.asarray(image), np.asarray(center, dtype=float)
        if (image.shape != (256, 256, 3) or image.dtype != np.uint8
                or center.shape != (2,) or not np.isfinite(center).all()
                or not np.isfinite(yaw)):
            raise ValueError("Require public native RGB and finite target XY/yaw")
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        local = self.slots[:, None, None, :2] + np.stack((self.x, self.y), -1)
        xy = local @ rotation.T + center
        world = np.concatenate((xy, np.full((*xy.shape[:-1], 1), self.top_z)), -1)
        pixels, depth = self.projection.project(world)
        u, v = pixels[..., 0], pixels[..., 1]
        valid = ((u >= 0) & (u < 255) & (v >= 0) & (v < 255) & (depth > 0)).mean((1, 2))
        patches = cv2.remap(image, u.reshape(-1, 32).astype(np.float32),
                            v.reshape(-1, 32).astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT).reshape(10, 24, 32, 3)
        return patches, valid


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(24 * 6 * 8, 32), nn.ReLU(), nn.Linear(32, 1),
    )


def tensor(patches):
    return torch.from_numpy(patches.copy()).permute(0, 3, 1, 2).float() / 255
