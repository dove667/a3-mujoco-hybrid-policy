"""Match independently visible source-row peaks in two RGB views."""

import numpy as np


VIEW_NAMES = ("front", "left_wrist")


def world_ray(pixel, camera, shape):
    height, width = shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(camera["fovy"]) / 2))
    u, v = pixel
    local = np.array([(u - (width - 1) / 2) / focal, ((height - 1) / 2 - v) / focal, -1])
    ray = np.asarray(camera["rotation"]) @ local
    return np.asarray(camera["pos"]), ray / np.linalg.norm(ray)


def midpoint(first, second):
    origin_a, ray_a = first
    origin_b, ray_b = second
    depth, _, rank, _ = np.linalg.lstsq(
        np.column_stack((ray_a, -ray_b)), origin_b - origin_a, rcond=None,
    )
    if rank != 2 or min(depth) <= 0:
        return None
    point_a = origin_a + depth[0] * ray_a
    point_b = origin_b + depth[1] * ray_b
    return (point_a + point_b) / 2, float(np.linalg.norm(point_a - point_b))


def associate_cells(readout, centers):
    cells = readout["row_image_cells"]
    if not cells:
        return None
    origin = np.asarray(readout["sampling_origin_world"])
    axis = np.asarray(readout["sampling_rotation_world"])[:, 1]
    row_positions = np.asarray([cell["row_position_local_m"] for cell in cells])
    expected = (centers - origin) @ axis
    selection = np.argmin(np.abs(row_positions[None, :] - expected[:, None]), axis=1)
    if len(set(selection.tolist())) != len(centers):
        return None
    if np.max(np.abs(row_positions[selection] - expected)) > 0.0045:
        return None
    return [cells[index] for index in selection]


def window_stereo(vision, observation, column, start):
    ids = list(range(20 * (column - 1) + start, 20 * (column - 1) + start + 5))
    scene = vision.estimate(observation, {
        "stage": "SELECT", "source_column": column, "source_start_index": start,
        "batch_index": 0, "target_column": 0, "count": 5,
        "planned_indices": ids, "requested_indices": ids,
    })
    centers = np.asarray(scene["cookies"]["centers"])
    readout = vision._v10_observe_selected_rows(observation, vision.last_cameras, centers, ids)
    rays = []
    for name in VIEW_NAMES:
        view = readout["per_camera"].get(name)
        cells = associate_cells(view, centers[ids]) if view is not None else None
        if cells is None:
            return None
        shape = observation[f"observation.images.{name}"].shape
        rays.append([world_ray(cell["peak_uv"], vision.last_cameras[name], shape) for cell in cells])
    matches = [midpoint(a, b) for a, b in zip(*rays, strict=True)]
    if any(match is None for match in matches):
        return None
    points = np.stack([point for point, _ in matches])
    separation = 1000 * max(error for _, error in matches)
    return separation, 1000 * float(np.ptp(points[:, 2]))
