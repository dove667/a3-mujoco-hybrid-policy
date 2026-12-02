"""Retain native horizontal RGB detail before source-presence convolutions."""

import cv2
import numpy as np
import torch
from torch import nn

ARCHITECTURE = "source_occupancy80_rgb256x192_stride8_hidden256_v1"


def rgb_inputs(images):
    tensors = []
    for camera in ("front", "left_wrist"):
        image = np.asarray(images[camera])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Require native256 uint8 RGB from front and left wrist")
        image = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
        tensors.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255)
    return torch.cat(tensors)


def make_model():
    return nn.Sequential(
        nn.Conv2d(6, 16, 5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(48 * 24 * 32, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, 80),
    )
