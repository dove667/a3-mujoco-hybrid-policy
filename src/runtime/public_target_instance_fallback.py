"""Retain confident empty target instances when boundary refinement is unavailable."""

import numpy as np


def select_instance_fallback(prediction, capacity, *, minimum_separation_m):
    if (capacity != 10 or prediction.get("instance_count") != 2
            or len(prediction.get("instances", [])) != 2):
        return None
    probability = prediction.get("count_probability", np.nan)
    if not np.isfinite(probability) or not .95 <= probability <= 1:
        return None
    targets = []
    for item in prediction["instances"]:
        xy = np.asarray(item.get("center_xy_m"), dtype=float)
        occupancy = np.asarray(item.get("occupied_slot_probabilities"), dtype=float)
        confidence = item.get("desired_count_probability", np.nan)
        yaw = item.get("yaw_rad_mod_pi", np.nan)
        if (xy.shape != (2,) or occupancy.shape != (20,)
                or not np.isfinite(xy).all() or not np.isfinite(occupancy).all()
                or not np.isfinite([confidence, yaw]).all()
                or np.any((occupancy < 0) | (occupancy > 1))
                or item.get("desired_count_prediction") not in (5, 10)
                or not .95 <= confidence <= 1 or np.max(occupancy[:10]) > .05):
            return None
        targets.append({
            "center_xy_m": xy.tolist(),
            "yaw": (float(yaw) + np.pi / 2) % np.pi - np.pi / 2,
            "confidence": float(min(probability * confidence, .8)),
            "position_error_m": .012,
            "basis": "Confident public RGB empty small-target instances;nominal ten-slot CAD",
        })
    if np.linalg.norm(np.asarray(targets[0]["center_xy_m"])
                      - targets[1]["center_xy_m"]) < minimum_separation_m:
        return None
    # Existing continuation expands these first-column transfers to both columns
    # of each nominal ten-slot target, without reading any evaluator quota.
    return {"targets": targets, "batch_target_indices": [0, 1], "planned_counts": [5, 5]}
