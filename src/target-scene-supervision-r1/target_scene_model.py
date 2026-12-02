"""RGB-only target-instance predictions for one unified filling instruction."""
import cv2
import numpy as np
import torch
from torch import nn

CENTER = np.asarray([.05, .10], np.float32)
SCALE = .10
INSTANCE_WIDTH = 27


def public_rgb_tensor(observation):
    views = []
    for camera in ("front", "left_wrist"):
        rgb = np.asarray(observation["observation.images." + camera])
        rgb = cv2.resize(rgb, (128, 96))
        views.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255)
    return torch.cat(views)


def make_model():
    return nn.Sequential(
        nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(48 * 12 * 16, 64), nn.ReLU(),
        nn.Dropout(.1), nn.Linear(64, 2 + 2 * INSTANCE_WIDTH),
    )


def unpack_prediction(output):
    return output[:, :2], output[:, 2:].reshape(-1, 2, INSTANCE_WIDTH)
