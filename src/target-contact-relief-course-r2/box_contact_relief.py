"""Bounded box-axis relief using public fingertip force and the RGB box belief."""

import numpy as np


class BoxXContactRelief:
    """Hold contact height and retreat toward the box center within slot slack."""

    def __init__(self, control, emit):
        self.control = control
        self.emit = emit
        self.original = control._place_pose
        self.key = None
        self.offset = np.zeros(3)
        self.last_step = -2
        control._place_pose = self.place_pose

    def restore(self):
        self.control._place_pose = self.original

    def sync_attempt(self):
        control = self.control
        key = control.batch_index, control.ledger.get("attempts", 0)
        if self.key != key:
            self.key = key
            self.offset[:] = 0
            self.last_step = -2

    def place_pose(self, scene, clearance=0.0):
        self.sync_attempt()
        position, rotation = self.original(scene, clearance)
        if not np.any(self.offset):
            return position, rotation
        self.shift_expected(self.offset)
        return np.asarray(position) + self.offset, rotation

    def shift_expected(self, world_delta):
        control = self.control
        reference = control._target_box_reference
        if reference is None or getattr(control, "_expected_local_center", None) is None:
            return
        yaw = float(reference.get("yaw", 0.0))
        c, s = np.cos(yaw), np.sin(yaw)
        delta = np.array([[c, s], [-s, c]]) @ world_delta[:2]
        control._expected_local_center[:2] += delta

    def before_action(self, observation):
        self.sync_attempt()
        control = self.control
        if (control.stage not in {"PLACE", "OPEN", "RELEASE_LIFT"}
                or control._repairing
                or not (control.current_report or {}).get("grasp_verified", False)
                or control.total_steps - self.last_step < 2):
            return
        reference = control._target_box_reference
        if reference is None or float(reference.get("confidence", 0)) < .65:
            return
        force = np.asarray(observation["observation.force"], dtype=float)
        pose = np.asarray(observation["observation.eef_pose"], dtype=float)
        if (force.size < 14 or pose.size < 7
                or not np.isfinite(force[12:14]).all()
                or not np.isfinite(pose[:3]).all()
                or max(force[12:14]) <= max(3.0, 2.5 * control._target_force)):
            return
        yaw = float(reference.get("yaw", 0.0))
        center = np.asarray(reference["center"], dtype=float)
        if not np.isfinite(center).all() or not np.isfinite(yaw):
            return
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        local_x = float((pose[:3] - center) @ axis)
        inner = (control.geometry.target_bin_half_size_m[0]
                 - control.geometry.bin_wall_thickness_m)
        if not .6 * inner <= abs(local_x) <= inner + .020:
            return
        columns = np.unique(np.asarray(control.slots)[:, 0])
        if len(columns) < 2:
            return
        slack = max(0.0, float(np.min(np.diff(columns))) / 2 - control.half_size[0])
        remaining = max(0.0, slack - np.linalg.norm(self.offset[:2]))
        delta = -np.sign(local_x) * min(.0005, remaining) * axis
        goal = np.asarray(control._put_position)
        delta[2] = min(
            max(0.0, pose[2] - goal[2]),
            max(0.0, control.half_size[2] - self.offset[2]),
        )
        if np.linalg.norm(delta) < 1e-10:
            return
        self.offset += delta
        self.last_step = control.total_steps
        control._put_position = goal + delta
        if control.stage == "RELEASE_LIFT":
            control._release_lift = np.asarray(control._release_lift) + delta
        self.shift_expected(delta)
        self.emit({
            "event": "box_x_contact_relief",
            "controller_step": control.total_steps,
            "batch": control.batch_index,
            "stage": control.stage,
            "public_pad_force": force[12:14].tolist(),
            "eef_box_x": local_x,
            "world_delta_m": delta.tolist(),
            "cumulative_offset_m": self.offset.tolist(),
            "slot_slack_limit_m": slack,
        })
