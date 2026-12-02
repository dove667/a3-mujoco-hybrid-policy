"""Bound release opening using the existing public held-width estimate."""

import numpy as np
from v10_leaves_17e0363838a9.two10_inner.rule_controller import (
    gap_from_opening,
    opening_from_gap,
)


class ReleaseClearance:
    def __init__(self, control, extra_gap_m, emit, enabled=True):
        if not 0 < extra_gap_m <= 0.006:
            raise ValueError("Release clearance must be positive and at most6mm")
        self.control = control
        self.extra_gap_m = extra_gap_m
        self.emit = emit
        self.enabled = enabled
        self.changed_releases = 0
        self.original_act = control.act
        self.installed_act = self._act
        control.act = self.installed_act

    def _act(self, observation, scene):
        control = self.control
        previous = control.stage
        action = self.original_act(observation, scene)
        if (
            not self.enabled
            or previous != "PLACE"
            or control.stage != "OPEN"
            or getattr(control, "_repairing", False)
            or not 1 <= control.count <= 5
        ):
            return action
        report = control.current_report or {}
        width = report.get("release_actual_width_m")
        if (
            report.get("grasp_verified") is not True
            or width is None
            or not np.isfinite(width)
            or not 0.004 <= width <= 0.05
        ):
            return action
        original = float(control._release_goal)
        if not np.isfinite(original):
            return action
        goal = min(original, opening_from_gap(float(width) + self.extra_gap_m))
        if goal >= original:
            return action
        control._release_goal = goal
        report.update(
            release_opening_goal=goal,
            release_gap_goal_m=gap_from_opening(goal),
        )
        self.changed_releases += 1
        self.emit(
            {
                "event": "cap_public_release_clearance",
                "controller_step": control.total_steps,
                "batch": control.batch_index,
                "count": control.count,
                "public_estimated_width_m": float(width),
                "original_opening_goal": original,
                "capped_opening_goal": goal,
                "extra_gap_m": self.extra_gap_m,
                "input_contract": "Own PLACE-to-OPEN transition and verified public grasp width; original contact/count/placement checks retained",
            }
        )
        return action

    def restore(self):
        if self.control.act is not self.installed_act:
            raise ValueError("Release wrapper changed outside its owner")
        self.control.act = self.original_act
