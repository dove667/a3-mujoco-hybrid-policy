"""Initial public RGB inputs and offline target-center labels."""

import cv2
import numpy as np
import torch


def rgb_inputs(images, mode):
    if mode not in ('full', 'front_only'):
        raise ValueError(f'Unknown target input mode: {mode}')
    tensors = []
    for camera in ('front', 'left_wrist'):
        rgb = np.asarray(images[camera])
        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError('Target-localization inputs must be native256 uint8 RGB')
        resized = cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
        if mode == 'front_only' and camera == 'left_wrist':
            tensor = torch.zeros_like(tensor)
        tensors.append(tensor)
    return torch.cat(tensors)


def offline_target_origin(metadata):
    return np.asarray(metadata['target_bin_position'][:2], dtype=np.float32)
