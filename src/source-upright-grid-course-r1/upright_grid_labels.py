"""Offline available/upright labels; actor runtime must never import this module."""

import numpy as np
from occupancy_labels import offline_source_mask


def offline_available_upright(metadata, cutoff_degrees=3.):
    quaternions = np.asarray(metadata["cookie_quaternions"], dtype=float)
    if quaternions.shape != (80, 4) or not np.isfinite(quaternions).all():
        raise ValueError("Expected 80 finite WXYZ cookie quaternions")
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Invalid cookie quaternion")
    quaternions = quaternions / norms[:, None]
    cosine = 1 - 2 * np.square(quaternions[:, 1:3]).sum(1)
    upright = cosine >= np.cos(np.deg2rad(cutoff_degrees))
    return offline_source_mask(metadata) * upright.astype(np.float32)
