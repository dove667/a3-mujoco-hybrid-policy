"""Guard and apply an RGB target-pose proposal beyond the old local search."""
import numpy as np


def select_target_pose(prediction, nominal_xy):
    if prediction["instance_count"] != 1 or prediction["count_probability"] < .95:
        return None
    item = prediction["instances"][0]
    if (item.get("geometry_status") != "pale_instance_refined"
            or item["contour_rectangle_area_fraction"] < .8
            or item["center_change_m"] > .02):
        return None
    xy = np.asarray(item["center_xy_m"], dtype=float)
    yaw = (float(item["yaw_rad_mod_pi"]) + np.pi / 2) % np.pi - np.pi / 2
    if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(yaw):
        return None
    outside_original_search = (
        abs(yaw) > .085 or np.max(np.abs(xy - np.asarray(nominal_xy))) > .045
    )
    if not outside_original_search:
        return None
    return {
        "center_xy_m": xy.tolist(), "yaw": yaw,
        "confidence": float(np.clip(
            prediction["count_probability"] * item["contour_rectangle_area_fraction"], 0, 1
        )),
        "position_error_m": .006,
        "basis": "Learned RGB instance plus pale-outline geometry outside old local pose bounds",
    }


def apply_target_pose(boxes, proposal):
    result = dict(boxes)
    target = dict(boxes["target_box"])
    center = np.asarray(target["center"]).copy()
    center[:2] = proposal["center_xy_m"]
    target.update(
        center=center, yaw=proposal["yaw"], confidence=proposal["confidence"],
        position_error_m=proposal["position_error_m"],
        position_source="initial public RGB instance geometry",
    )
    result["target_box"] = target
    return result
