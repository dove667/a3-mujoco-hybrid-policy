"""Compose predicted source geometry with a publicly observed grasp frame."""

import numpy as np
from scipy.spatial.transform import Rotation


def source_group_center(endpoints, layout, indices, height):
    endpoints = np.asarray(endpoints, dtype=float)
    layout = np.asarray(layout, dtype=float)
    indices = np.asarray(indices, dtype=int)
    if (endpoints.shape != (4,) or not np.isfinite(endpoints).all()
            or layout.ndim != 2 or layout.shape[1] not in (2, 3) or not len(indices)
            or indices.min() < 0 or indices.max() >= len(layout)):
        raise ValueError('Invalid initial source prediction or nominal group')
    columns = np.unique(layout[:, 0])
    selected_x = layout[indices, 0]
    if not np.allclose(selected_x, selected_x[0]):
        raise ValueError('A source anchor requires one source column')
    column = int(np.argmin(abs(columns - selected_x[0])))
    members = np.flatnonzero(np.isclose(layout[:, 0], columns[column]))
    members = members[np.argsort(layout[members, 1])]
    if len(members) < 5:
        raise ValueError('The endpoint model defines the virtual first-five center')
    ranks = np.asarray([int(np.flatnonzero(members == index)[0]) for index in indices])
    pitch = float(np.median(np.diff(layout[members, 1])))
    xs = np.linspace(endpoints[0], endpoints[2], len(columns))
    ys = np.linspace(endpoints[1], endpoints[3], len(columns))
    return np.array([xs[column], ys[column] + (ranks.mean() - 2) * pitch, height])


def anchored_payload(source_center, source_rotation, grasp_eef):
    center = np.asarray(source_center, dtype=float)
    rotation = np.asarray(source_rotation, dtype=float)
    pose = np.asarray(grasp_eef, dtype=float)
    if (center.shape != (3,) or rotation.shape != (3, 3) or pose.shape != (7,)
            or not np.isfinite(np.r_[center, rotation.ravel(), pose]).all()):
        raise ValueError('Require finite source geometry and public grasp pose')
    tool = Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()
    return tool.T @ (center - pose[:3]), tool.T @ rotation
