"""Stage the wrist motion of a verified load over a partially filled box."""

import numpy as np


class VerticalFirstTransport:
    HOVER_MARGIN_M = .032
    MINIMUM_RISE_M = .020
    MAXIMUM_RISE_M = .065
    POSITION_TOLERANCE_M = .0015
    ORIENTATION_TOLERANCE_RAD = .025
    MAXIMUM_TRANSLATION_DROP_M = .007
    MAXIMUM_STEPS = 160

    def __init__(self, control, emit):
        self.control = control
        self.emit = emit
        self.original_servo = control._servo
        self.active = None
        self.interrupted = set()
        control._servo = self.servo

    def restore(self):
        self.control._servo = self.original_servo

    def payload_verified(self, report):
        return (self.control.count == 5 and report.get("grasp_verified") is True
                and report.get("observed_held_count") == 5)

    def eligible(self, report, pads):
        control = self.control
        box = control._target_box_reference or {}
        if (control._repairing or not self.payload_verified(report)
                or not box.get("anchor_confirmed") or min(pads) < .25 or max(pads) > 2.5):
            return False
        releases = {
            row["batch_index"] for row in control.batch_reports
            if row["batch_index"] < control.batch_index
            and row.get("grasp_verified") is True and row.get("release_state") == "valid"
        }
        return len(releases) >= 2

    def begin(self, key, position, rotation, target):
        height = max(position[2] + self.MINIMUM_RISE_M, target[2] + self.HOVER_MARGIN_M)
        if not np.isfinite(height) or height - position[2] > self.MAXIMUM_RISE_M:
            return False
        self.active = {
            "key": key, "started": self.control.total_steps, "phase": "raise",
            "origin": np.r_[position[:2], height], "initial_rotation": rotation.copy(),
            "weak_contacts": 0,
        }
        self.emit({"event": "begin_vertical_first_loaded_transport",
                   "batch": key[0], "attempt": key[1], "count": self.control.count,
                   "hover_height_m": float(height)})
        return True

    def reached(self, position, rotation, target, desired_rotation):
        cosine = (np.trace(desired_rotation.T @ rotation) - 1) / 2
        return (np.linalg.norm(target - position) <= self.POSITION_TOLERANCE_M
                and cosine >= np.cos(self.ORIENTATION_TOLERANCE_RAD))

    def recover(self):
        self.interrupted.add(self.active["key"])
        self.active = None
        self.control._b2_begin("staged transport could not maintain verified clearance or grip")
        return self.control._hold(), False

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        if control.stage != "TRANSPORT" or report.get("attempt") is None:
            self.active = None
            return self.original_servo(observation, target, rotation, speed, tolerance)

        key = control.batch_index, report["attempt"]
        if key in self.interrupted:
            return self.original_servo(observation, target, rotation, speed, tolerance)
        if self.active is not None and self.active["key"] != key:
            self.active = None
        pads = np.asarray(observation["observation.force"])[12:14]
        if pads.shape != (2,) or not np.isfinite(pads).all():
            if self.active is not None:
                return self.recover()
            return self.original_servo(observation, target, rotation, speed, tolerance)
        position, actual_rotation = control._snapshot_pose(observation)
        if self.active is None:
            if not self.eligible(report, pads) or not self.begin(key, position, actual_rotation, target):
                return self.original_servo(observation, target, rotation, speed, tolerance)

        staged = self.active
        staged["weak_contacts"] = staged["weak_contacts"] + 1 if max(pads) < .10 else 0
        if (max(pads) > 8 or staged["weak_contacts"] >= 2
                or control.total_steps - staged["started"] >= self.MAXIMUM_STEPS
                or not self.payload_verified(report)):
            return self.recover()

        origin = staged["origin"]
        if staged["phase"] == "raise":
            if not self.reached(position, actual_rotation, origin, staged["initial_rotation"]):
                action, _ = self.original_servo(observation, origin, staged["initial_rotation"], min(speed, .003), tolerance)
                return action, False
            staged["phase"] = "orient"
        if staged["phase"] == "orient":
            if not self.reached(position, actual_rotation, origin, rotation):
                action, _ = self.original_servo(observation, origin, rotation, min(speed, .002), tolerance)
                return action, False
            staged["phase"] = "translate"
        if position[2] < origin[2] - self.MAXIMUM_TRANSLATION_DROP_M:
            return self.recover()

        hover = np.r_[target[:2], origin[2]]
        action, native_reached = self.original_servo(observation, hover, rotation, min(speed, .005), tolerance)
        return action, native_reached and self.reached(position, actual_rotation, hover, rotation)
