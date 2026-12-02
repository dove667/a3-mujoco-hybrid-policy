"""Test a raised set-down when early descent triggers an apparently false slip alarm."""

from collections import deque

import numpy as np
from evaluate_two10_base_clearance_release import BaseClearanceRelease, BaseClearanceReleaseHybrid
from evaluate_two10_carry_slip_recheck import SLIP_REASON


class EarlyDescentRelease(BaseClearanceRelease):
    def __init__(self, context):
        super().__init__(context)
        self.descent_grip = deque(maxlen=5)
        self.raised_set_down = None
        self.released_on_alarm = set()
        self.recover_before_set_down = self.controller._start_source_recovery
        self.controller._start_source_recovery = self.release_after_early_alarm

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        control = self.controller
        if control.stage not in {"TRANSPORT", "PLACE"}:
            self.descent_grip.clear()
        else:
            self.descent_grip.append((
                control.batch_index, float(observation["observation.state"][7]), control._touch(observation),
            ))
        if self.raised_set_down is None or control.stage != "PLACE":
            self.raised_set_down = None
            return scene

        started, grasp_opening = self.raised_set_down
        held = scene.get("held") or {}
        _, opening, pads = self.descent_grip[-1]
        if (
            control.total_steps - started >= 24 or abs(opening - grasp_opening) > 0.0015
            or not 0.95 <= min(pads) <= max(pads) <= 2.4
            or float(held.get("slip_m") or 0) > 0.014
        ):
            self.raised_set_down = None
            self.recover_before_set_down("raised set-down lost its stable grasp", carrying=True)
            return scene
        return {**scene, "held": {**held, "slip_m": min(float(held.get("slip_m") or 0), 0.003)}}

    def release_after_early_alarm(self, reason, carrying=False):
        control = self.controller
        batch = control.batch_index
        if (
            reason != SLIP_REASON or not carrying or control.stage != "PLACE" or control._repairing
            or control._placement_goal is None or not 1 <= control.phase_steps <= 5
            or not self.checked_descent or self.contact_height is not None
            or batch in self.released_on_alarm or batch in self.elevated_batches
            or len(self.descent_grip) != self.descent_grip.maxlen
        ):
            return self.recover_before_set_down(reason, carrying)

        if (
            not all(index == batch and 1.1 <= min(pads) <= max(pads) <= 1.85
                    and abs(pads[0] - pads[1]) <= 0.2 for index, _, pads in self.descent_grip)
            or np.ptp([opening for _, opening, _ in self.descent_grip]) > 0.0015
        ):
            return self.recover_before_set_down(reason, carrying)

        position, rotation = control._snapshot_pose(control._obs)
        target, desired_rotation = control._placement_goal
        offset = position - target
        alignment = (np.trace(rotation.T @ desired_rotation) - 1.0) / 2.0
        held = control._scene.get("held") or {}
        if (
            not 0.045 <= offset[2] <= 0.080 or np.linalg.norm(offset[:2]) > 0.004
            or alignment < np.cos(np.deg2rad(5))
            or held.get("count") != control.count or float(held.get("count_confidence") or 0) < 0.65
            or not 0.004 < float(held.get("slip_m") or 0) <= 0.014
        ):
            return self.recover_before_set_down(reason, carrying)

        landing = position - np.array([0.0, 0.0, 0.030])
        control._placement_goal = (landing, rotation)
        control._slip_exceedances = 0
        control._last_progress = control.total_steps
        self.raised_set_down = (control.total_steps, self.descent_grip[-1][1])
        self.released_on_alarm.add(batch)
        self.log("early_descent_raised_release", native_distance_mm=float(offset[2] * 1000),
                 wrist_goal_m=landing.tolist())


class EarlyDescentReleaseHybrid(BaseClearanceReleaseHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, BaseClearanceRelease):
            self.active.controller = EarlyDescentRelease(context)
            self.active.policy = self.active.controller
