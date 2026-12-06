"""Recover a source column's lateral position from matched RGB row peaks."""

import numpy as np

from project_source_window_stereo import VIEW_NAMES, associate_cells, midpoint, world_ray


def observe_window_center(vision, observation, column, start):
    ids = list(range(20 * (column - 1) + start, 20 * (column - 1) + start + 5))
    scene = vision.estimate(observation, {
        "stage": "SELECT", "source_column": column, "source_start_index": start,
        "batch_index": 0, "target_column": 0, "count": 5,
        "planned_indices": ids, "requested_indices": ids,
    })
    centers = np.asarray(scene["cookies"]["centers"])
    rows = vision._v10_observe_selected_rows(observation, vision.last_cameras, centers, ids)
    rays = []
    for camera in VIEW_NAMES:
        row = rows["per_camera"].get(camera)
        cells = associate_cells(row, centers[ids]) if row is not None else None
        if cells is None:
            return None
        shape = observation[f"observation.images.{camera}"].shape
        calibration = vision.last_cameras[camera]
        rays.append([world_ray(cell["peak_uv"], calibration, shape) for cell in cells])
    matches = [midpoint(a, b) for a, b in zip(*rays, strict=True)]
    if any(match is None for match in matches):
        return None
    points = np.stack([point for point, _ in matches])
    separation = max(error for _, error in matches)
    if separation > 0.0018 or np.ptp(points[:, 0]) > 0.005 or np.ptp(points[:, 2]) > 0.0025:
        return None
    return float(np.median(points[:, 0]))
