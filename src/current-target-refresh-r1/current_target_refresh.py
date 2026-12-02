"""Refresh single-target geometry from supported current RGB outlines during transport."""

import copy

import numpy as np
from public_target_pose import apply_target_pose


def select_current_target_pose(scene):
    """Reuse existing public outline quality bounds within the nominal pose range."""
    if scene.get("instance_count") != 1 or scene.get("count_probability", 0) < .95:
        return None
    rows = scene.get("instances", [])
    if len(rows) != 1:
        return None
    target = rows[0]
    quality = [scene.get("count_probability", 0),
               target.get("contour_rectangle_area_fraction", 0),
               target.get("center_change_m", float("inf")),
               target.get("desired_count_probability", 0)]
    if not np.isfinite(quality).all() or not 0 <= quality[2] <= .02:
        return None
    if (target.get("geometry_status") != "pale_instance_refined"
            or target.get("contour_rectangle_area_fraction", 0) < .8
            or target.get("center_change_m", float("inf")) > .02
            or target.get("desired_count_prediction") != 10
            or target.get("desired_count_probability", 0) < .95):
        return None
    xy = np.asarray(target.get("center_xy_m"), dtype=float)
    yaw = (float(target.get("yaw_rad_mod_pi", float("nan"))) + np.pi / 2) % np.pi - np.pi / 2
    if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(yaw):
        return None
    return {
        "center_xy_m": xy.tolist(), "yaw": yaw,
        "confidence": float(np.clip(
            scene["count_probability"] * target["contour_rectangle_area_fraction"], 0, 1)),
        "position_error_m": .006,
        "basis": "Current public RGB instance with supported pale outline",
    }


def eligible_refresh_scene(scene, capacity):
    """Keep dual, nonempty, large and unresolved initial target routing unchanged."""
    pose = select_current_target_pose(scene)
    if capacity != 10 or pose is None:
        return False
    occupancy = np.asarray(scene["instances"][0].get("occupied_slot_probabilities"), dtype=float)
    return bool(occupancy.shape == (20,) and np.isfinite(occupancy).all()
                and np.all((occupancy >= 0) & (occupancy <= 1))
                and np.all(occupancy[:10] <= .05))


class CurrentTargetRefresh:
    """Wrap one vision instance; carry a reliable pose for at most30 own steps."""

    def __init__(self, vision, control, read_scene, emit):
        self.vision = vision
        self.control = control
        self.read_scene = read_scene
        self.emit = emit
        self.original_fit = vision._fit_boxes
        self.batch = None
        self.pose = None
        self.accepted_step = None
        self.last_read_step = None
        self.installed = True

        def fit(observation, cameras):
            return self.fit(observation, cameras)

        self.wrapper = fit
        vision._fit_boxes = fit

    def fit(self, observation, cameras):
        boxes = self.original_fit(observation, cameras)
        control = self.control
        if self.batch != control.batch_index:
            self.batch = control.batch_index
            self.pose = None
            self.accepted_step = None
            self.last_read_step = None
        if control.stage not in {"TRANSPORT", "PREPLACE_OBSERVE"}:
            return boxes
        step = control.total_steps
        if self.last_read_step != step:
            self.last_read_step = step
            scene = self.read_scene(observation)
            proposal = select_current_target_pose(scene)
            if proposal is not None:
                self.pose = proposal
                self.accepted_step = step
            self.emit({
                "event": "read_current_public_target", "controller_motor": step,
                "batch": self.batch, "accepted": proposal is not None,
                "proposal": proposal,
                "cached_age_steps": step - self.accepted_step if self.pose is not None else None,
            })
        if self.pose is None or step - self.accepted_step > 30:
            return boxes
        updated = apply_target_pose(boxes, self.pose)
        self.vision.v6_target_anchor = copy.deepcopy(updated["target_box"])
        self.emit({
            "event": "apply_current_public_target", "controller_motor": step,
            "batch": self.batch, "cached_age_steps": step - self.accepted_step,
            "proposal": self.pose,
        })
        return updated

    def restore(self):
        if not self.installed:
            return
        if self.vision._fit_boxes is not self.wrapper:
            raise ValueError("Another component replaced the current-target hook")
        self.vision._fit_boxes = self.original_fit
        self.installed = False
