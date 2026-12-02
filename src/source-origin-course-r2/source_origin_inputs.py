"""Shared RGB preprocessing and offline source-grid labels for localization."""

import cv2
import numpy as np
import torch


def rgb_inputs(images, mode):
    if mode not in ('full', 'source_crop'):
        raise ValueError(f'Unknown source input mode: {mode}')
    tensors = []
    for camera in ('front', 'left_wrist'):
        rgb = np.asarray(images[camera])
        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError('Source-localization inputs must be native256 uint8 RGB')
        if mode == 'source_crop' and camera == 'front':
            rgb = rgb[35:205, 20:250]
        resized = cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA)
        tensors.append(torch.from_numpy(resized).permute(2, 0, 1).float() / 255)
    return torch.cat(tensors)


def offline_grid_origin(scene, metadata):
    nominal = np.asarray(scene.cookie_source_positions_m)[:5].mean(0)
    translation = np.asarray(metadata['source_bin_position'][:2]) - np.asarray(scene.source_bin_center_m)
    return np.asarray(nominal + translation, dtype=np.float32)
