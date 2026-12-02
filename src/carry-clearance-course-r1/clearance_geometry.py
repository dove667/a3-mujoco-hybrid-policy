"""Bound a gripper/payload rotation sweep using nominal public CAD points."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def required_height(points_tool, start_rotation, end_rotation, obstacle_top, margin, samples=33):
    points = np.asarray(points_tool, dtype=float)
    rotations = np.asarray([start_rotation, end_rotation], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or rotations.shape != (2, 3, 3)
            or not np.isfinite(rotations).all() or samples < 2
            or not np.isfinite(obstacle_top) or not np.isfinite(margin) or margin < 0):
        raise ValueError('Require finite CAD points, rotations and nonnegative margin')
    for rotation in rotations:
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
            raise ValueError('Sweep endpoints must be rotation matrices')
    endpoints = Rotation.from_matrix(rotations)
    angle = float((endpoints[0].inv() * endpoints[1]).magnitude())
    if angle < 1e-12:
        sampled = rotations[:1]
        sampling_margin = 0.0
    else:
        sampled = Slerp([0, 1], endpoints)(np.linspace(0, 1, samples)).as_matrix()
        radius = float(np.linalg.norm(points, axis=1).max())
        # A point moves at most radius * angular_distance between samples.
        sampling_margin = radius * angle / (2 * (samples - 1))
    minimum = min(float((points @ rotation.T)[:, 2].min()) for rotation in sampled)
    height = float(obstacle_top + margin + sampling_margin - minimum)
    return height, {'minimum_sampled_z_offset_m': minimum,
                    'sampling_margin_m': sampling_margin,
                    'rotation_angle_rad': angle, 'margin_m': float(margin)}
