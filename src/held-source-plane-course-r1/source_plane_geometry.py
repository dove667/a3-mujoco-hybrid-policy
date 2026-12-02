"""Infer packet center from an RGB source-column plane and public grasp pose."""

import numpy as np
from scipy.spatial.transform import Rotation

PAD_MIDPOINT_TOOL = np.array([0.0, -0.014676, 0.0])


def source_plane_center(endpoints, grasp_eef, nominal_cookie_height):
    """Solve the source-normal and height constraints on the jaw midplane."""
    endpoints = np.asarray(endpoints, dtype=float)
    pose = np.asarray(grasp_eef, dtype=float)
    height = float(nominal_cookie_height)
    if (endpoints.shape != (4,) or pose.shape != (7,)
            or not np.isfinite(np.r_[endpoints, pose, height]).all()
            or np.linalg.norm(pose[3:]) < 0.1):
        raise ValueError("Require finite RGB endpoints, public grasp pose and nominal height")
    direction = endpoints[2:] - endpoints[:2]
    span = float(np.linalg.norm(direction))
    if span < 0.03:
        return None
    normal = np.r_[direction / span, 0.0]
    columns = np.linspace(endpoints[:2], endpoints[2:], 4)
    rotation = Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()
    pad_world = pose[:3] + rotation @ PAD_MIDPOINT_TOOL
    distances = abs((columns - pad_world[:2]) @ normal[:2])
    order = np.argsort(distances)
    spacing = span / 3
    index = int(order[0])
    margin = float(distances[order[1]] - distances[index])
    if distances[index] > 0.45 * spacing or margin < 0.15 * spacing:
        return None
    source_point = np.r_[columns[index], height]
    matrix = np.array([
        [normal @ rotation[:, 1], normal @ rotation[:, 2]],
        [rotation[2, 1], rotation[2, 2]],
    ])
    if np.linalg.cond(matrix) > 3:
        return None
    target = [normal @ (source_point - pose[:3]), height - pose[2]]
    center = np.r_[0.0, np.linalg.solve(matrix, target)]
    if np.linalg.norm(center) > 0.1:
        return None
    return center, {
        "source_column_inferred": index + 1,
        "pad_to_column_distance_m": float(distances[index]),
        "column_margin_m": margin,
        "column_spacing_m": spacing,
    }
