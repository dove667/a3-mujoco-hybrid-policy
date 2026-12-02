"""Estimate a held five-cookie center from public source RGB and grasp pose."""

import numpy as np
from scipy.spatial.transform import Rotation

from v10_leaves_17e0363838a9.two10_inner.rule_controller import (
    PAD_OFFSET,
    gap_from_opening,
)


def predict_center(endpoints, reference, observation, scene):
    """Return a center-only prior after checking public bilateral grip evidence."""
    if reference is None:
        return None
    endpoints = np.asarray(endpoints, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if (
        endpoints.shape != (4,)
        or reference.shape != (7,)
        or not np.isfinite(endpoints).all()
        or not np.isfinite(reference).all()
        or endpoints[2] <= endpoints[0]
        or np.linalg.norm(reference[3:]) < 1e-8
    ):
        return None
    pads = np.asarray(observation["observation.force"])[12:14]
    gap = gap_from_opening(float(observation["observation.state"][7]))
    width = 10 * scene.cookie_half_size_m[1]
    if (
        not np.isfinite(pads).all()
        or not np.isfinite(gap)
        or min(pads) < 1
        or max(pads) > 2.2
        or abs(pads[0] - pads[1]) > 0.25
        or abs(gap - width) > 0.0025
    ):
        return None

    tool = Rotation.from_quat([*reference[4:7], reference[3]]).as_matrix()
    layout = np.asarray(scene.cookie_source_positions_m)
    pitch = float(np.median(np.diff(np.unique(layout[:, 1]))))
    candidates = []
    # The existing source reader predicts the centers of the first five-cookie
    # windows in the outer columns; virtual windows need no object identities.
    for column in range(4):
        base = endpoints[:2] * (1 - column / 3) + endpoints[2:] * column / 3
        for start in range(16):
            world = np.r_[base + [0.0, start * pitch], scene.cookie_model_z_m]
            local = tool.T @ (world - reference[:3])
            candidates.append(
                (np.linalg.norm(local - PAD_OFFSET), column, start, local)
            )
    distance, column, start, center = min(candidates, key=lambda item: item[0])
    if np.linalg.norm(center) > 0.10:
        return None
    center = center.copy()
    center[0] = PAD_OFFSET[0]
    return {
        "center_tool": center.tolist(),
        "column": column,
        "virtual_window_start": start,
        "pad_distance_m": float(distance),
    }
