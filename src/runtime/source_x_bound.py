"""Bound source X estimates while retaining public visual Y and contact control."""

import numpy as np


def grid_group_xy(endpoints, column, start, count, pitch):
    endpoints = np.asarray(endpoints, dtype=float).reshape(2, 2)
    if column not in range(1, 5) or start < 0 or count < 1 or start + count > 20:
        raise ValueError("Invalid nominal source window")
    cross = endpoints[1] - endpoints[0]
    width = np.linalg.norm(cross)
    if not np.isfinite(endpoints).all() or width <= 0:
        raise ValueError("Invalid public RGB grid")
    along = np.array([-cross[1], cross[0]]) / width
    first_five_center = endpoints[0] + cross * ((column - 1) / 3)
    return first_five_center + along * ((start + (count - 1) / 2 - 2) * pitch)


def bound_scene_x(scene, anchor_x, half_width, pad):
    """Modify only source center X and an already available local alignment goal."""
    if not np.isfinite(anchor_x) or not 0 < half_width <= .008:
        raise ValueError("Invalid source X bound")
    lower, upper = anchor_x - half_width, anchor_x + half_width
    largest_shift = 0.0
    group = scene.get("group")
    if group and group.get("center") is not None:
        center = np.array(group["center"], dtype=float)
        previous = float(center[0])
        center[0] = np.clip(center[0], lower, upper)
        group["center"] = center
        largest_shift = abs(float(center[0]) - previous)
    local = scene.get("local_align") or {}
    if local.get("state") in {"aligned", "correct"}:
        desired = local.get("desired_pad_mid_world")
        if desired is None and local.get("correction_world") is not None:
            desired = pad + local["correction_world"]
        if desired is not None:
            desired = np.array(desired, dtype=float)
            previous = float(desired[0])
            desired[0] = np.clip(desired[0], lower, upper)
            local["desired_pad_mid_world"] = desired
            largest_shift = max(largest_shift, abs(float(desired[0]) - previous))
    return largest_shift
