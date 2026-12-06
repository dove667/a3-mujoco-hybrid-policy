"""Propose destinations for two empty five-cookie targets from public predictions."""
import numpy as np


def select_schedule(prediction, capacity, *, minimum_separation_m):
    if (capacity != 10 or prediction["instance_count"] != 2
            or len(prediction["instances"]) != 2
            or not np.isfinite(prediction["count_probability"])
            or prediction["count_probability"] < .95):
        return None
    targets = []
    for item in prediction["instances"]:
        if item.get("geometry_status") != "pale_instance_refined":
            return None
        xy = np.asarray(item["center_xy_m"], dtype=float)
        occupied = np.asarray(item["occupied_slot_probabilities"], dtype=float)
        metrics = [item["contour_rectangle_area_fraction"], item["center_change_m"],
                   item["desired_count_probability"], item["yaw_rad_mod_pi"]]
        if (xy.shape != (2,) or not np.isfinite(xy).all()
                or occupied.shape != (20,) or not np.isfinite(occupied).all()
                or not np.isfinite(metrics).all()
                or np.any((occupied < 0) | (occupied > 1))):
            return None
        if (item["contour_rectangle_area_fraction"] < .8 or item["center_change_m"] > .02
                or item["desired_count_prediction"] != 5 or item["desired_count_probability"] < .95
                or np.max(occupied[:capacity]) > .05):
            return None
        targets.append({
            "center_xy_m": xy.tolist(),
            "yaw": (float(item["yaw_rad_mod_pi"]) + np.pi / 2) % np.pi - np.pi / 2,
            "confidence": float(np.clip(
                prediction["count_probability"] * item["contour_rectangle_area_fraction"], 0, 1)),
            "position_error_m": .006,
            "basis": "Public RGB target-instance prediction and supported boundary geometry",
        })
    if np.linalg.norm(np.asarray(targets[0]["center_xy_m"])
                      - targets[1]["center_xy_m"]) < minimum_separation_m:
        return None
    return {"targets": targets, "batch_target_indices": [0, 1], "planned_counts": [5, 5]}
