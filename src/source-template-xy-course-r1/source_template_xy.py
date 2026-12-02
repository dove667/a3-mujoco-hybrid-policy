"""Place a nominal axis-aligned source template using initial public RGB."""

from dataclasses import replace
import numpy as np


def positioned_layout(layout, endpoints):
    layout = np.asarray(layout, dtype=float)
    endpoints = np.asarray(endpoints, dtype=float)
    if layout.shape != (80, 2) or endpoints.shape != (4,):
        raise ValueError("Expected public 80-slot layout and four RGB endpoint coordinates")
    if not np.isfinite(layout).all() or not np.isfinite(endpoints).all() or endpoints[2] <= endpoints[0]:
        raise ValueError("Invalid source template geometry")
    columns = np.unique(layout[:, 0])
    if len(columns) != 4 or any(np.sum(np.isclose(layout[:, 0], x)) != 20 for x in columns):
        raise ValueError("Expected four axis-aligned nominal source columns")
    first_rows = np.sort(layout[np.isclose(layout[:, 0], columns[0]), 1])[:5]
    delta_y = float((endpoints[1] + endpoints[3]) / 2 - first_rows.mean())
    updated = layout.copy()
    new_columns = np.linspace(endpoints[0], endpoints[2], 4)
    for old, new in zip(columns, new_columns, strict=True):
        updated[np.isclose(layout[:, 0], old), 0] = new
    updated[:, 1] += delta_y
    return updated, new_columns, delta_y


def install_source_xy(vision, endpoints):
    scene = vision.config.cookie_transfer
    layout, columns, delta_y = positioned_layout(scene.cookie_source_positions_m, endpoints)
    scene = replace(
        scene,
        cookie_source_positions_m=tuple(map(tuple, layout.tolist())),
        source_bin_center_m=(float((columns[0] + columns[-1]) / 2),
                             float(scene.source_bin_center_m[1] + delta_y)),
    )
    vision.config = replace(vision.config, cookie_transfer=scene)
    vision.scene = scene
    vision.layout = layout
    vision.columns = columns
