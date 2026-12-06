"""Track a public rigid box outline while retaining its initial inferred capacity."""

import copy

import numpy as np
from boundary_axis_refinement import refine_target_regions


def measurement(scene):
    if scene.get("instance_count") != 1 or len(scene.get("instances", [])) != 1:
        return None
    target = scene["instances"][0]
    xy = np.asarray(target.get("center_xy_m"), dtype=float)
    values = np.asarray([
        target.get("yaw_rad_mod_pi", np.nan),
        target.get("short_side_m", np.nan), target.get("long_side_m", np.nan),
        target.get("contour_rectangle_area_fraction", np.nan),
        target.get("center_change_m", np.nan),
    ], dtype=float)
    if (xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(values).all()
            or target.get("geometry_status") != "pale_instance_refined"
            or not 0 < values[1] <= values[2]
            or not .8 <= values[3] <= 1.05 or not 0 <= values[4] <= .02):
        return None
    return xy, values


class PublicRimTemplate:
    """Use the last supported public outline as the next RGB search anchor."""

    def __init__(self, initial, *, refine=refine_target_regions):
        target = initial.get("instances", [{}])[0]
        occupied = np.asarray(target.get("occupied_slot_probabilities"), dtype=float)
        quality = np.asarray([initial.get("count_probability", np.nan),
                              target.get("desired_count_probability", np.nan),
                              initial.get("plane_z_m", np.nan)])
        if (measurement(initial) is None or not np.isfinite(quality).all()
                or quality[0] < .95 or quality[1] < .95
                or target.get("desired_count_prediction") != 20
                or occupied.shape != (20,) or not np.isfinite(occupied).all()
                or np.any((occupied < 0) | (occupied > .05))):
            raise ValueError("Require a supported public single empty cap20 template")
        self.scene = copy.deepcopy(initial)
        self.initial_shape = np.asarray([target["short_side_m"], target["long_side_m"]])
        self.refine = refine
        self.last_refined = None

    def read(self, image, camera):
        refined = self.refine(image, camera, self.scene, self.scene["plane_z_m"])
        self.last_refined = refined
        observed = measurement(refined)
        if observed is None:
            return None, "unsupported_current_outline"
        xy, values = observed
        prior = self.scene["instances"][0]
        if np.max(np.abs(values[1:3] / self.initial_shape - 1)) > .10:
            return None, "rigid_rim_shape_changed"
        if np.linalg.norm(xy - np.asarray(prior["center_xy_m"])) > .02:
            return None, "rim_center_jump"
        delta_yaw = abs((values[0] - prior["yaw_rad_mod_pi"] + np.pi / 2) % np.pi - np.pi / 2)
        if delta_yaw > np.deg2rad(15):
            return None, "rim_yaw_jump"
        # Capacity and occupancy belong to the initial scene. Only pose tracks RGB.
        prior["center_xy_m"] = xy.tolist()
        prior["yaw_rad_mod_pi"] = float(values[0])
        yaw = (values[0] + np.pi / 2) % np.pi - np.pi / 2
        return {
            "center_xy_m": xy.tolist(), "yaw": float(yaw),
            "confidence": float(np.clip(self.scene["count_probability"] * values[3], 0, 1)),
            "position_error_m": .006, "rim_area_fraction": float(values[3]),
            "basis": "Current supported RGB rim with initial public capacity and rigid-size reference",
        }, "supported_current_rim"
