"""Adjust an early first descent when the measured load nearly clips a side wall."""

from collections import deque

import numpy as np

from evaluate_two5_refit_carry_recheck import RefitCarryRecheck, RefitCarryRecheckHybrid
from measure_sidewall_clearance import assess_frame


def clearance_direction(metrics):
    if not metrics["valid"]:
        return 0
    current = metrics["observed"]
    planned = metrics["planned"]
    if not 40 <= current["bottom_mm"] <= 60:
        return 0
    left = current["left_margin_mm"]
    right = current["right_margin_mm"]
    if -3 <= left <= 2 and planned["left_margin_mm"] <= 5 and planned["right_margin_mm"] >= 12:
        return 1
    if -3 <= right <= 2 and planned["right_margin_mm"] <= 5 and planned["left_margin_mm"] >= 12:
        return -1
    return 0


class FirstDescentClearance(RefitCarryRecheck):
    def __init__(self, context, front_row):
        super().__init__(context, front_row)
        self.wall_samples = deque(maxlen=3)
        self.wall_adjustment_used = False

    def estimate(self, observation, request):
        scene = super().estimate(observation, request)
        control = self.controller
        if (
            self.wall_adjustment_used or control.stage != "PLACE" or control.batch_index != 0
            or control._repairing or self.pending is not None or control._placement_goal is None
        ):
            self.wall_samples.clear()
            return scene

        pads = control._touch(observation)
        held = scene.get("held") or {}
        box = control._target_box_reference or {}
        if not (
            1.0 <= min(pads) <= max(pads) <= 2.2 and abs(pads[0] - pads[1]) <= 0.22
            and float(held.get("pose_confidence") or 0) >= 0.72
            and float(held.get("count_confidence") or 0) >= 0.65
            and held.get("slip_m") is not None and float(held["slip_m"]) <= 0.0025
            and box.get("visible") and not box.get("occluded") and float(box.get("confidence") or 0) >= 0.75
        ):
            self.wall_samples.clear()
            return scene

        center = np.asarray(box.get("center"), dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            self.wall_samples.clear()
            return scene
        position, rotation = control._snapshot_pose(observation)
        metrics = assess_frame({
            "step": len(self.trace), "held": held, "frozen_box": {**box, "center": center.tolist()},
            "wrist_m": position,
            "wrist_rotation": rotation, "goal": control._placement_goal,
        }, control.geometry)
        direction = clearance_direction(metrics)
        self.wall_samples.append(direction)
        if direction == 0 or len(self.wall_samples) < self.wall_samples.maxlen:
            return scene
        if any(value != direction for value in self.wall_samples):
            return scene

        yaw = float(box["yaw"])
        shift = 0.004 * direction * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        target, _ = control._placement_goal
        # The reset-view row anchor tracks the target array identity.
        target[:] += shift
        self.wall_adjustment_used = True
        self.log("first_descent_clearance_shift", clearance=metrics["observed"],
                 planned=metrics["planned"], shift_mm=(1000 * shift).tolist())
        return scene


class FirstDescentClearanceHybrid(RefitCarryRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, RefitCarryRecheck):
            self.close()
            self.controller = FirstDescentClearance(context, lambda: self.initial_y)
            self.policy = self.controller
