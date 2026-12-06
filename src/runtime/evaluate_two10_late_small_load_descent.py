"""Test a short continuation for a small, stable load close to its anchored seat."""

import numpy as np
from evaluate_two10_anchored_descent import AnchoredDescent, AnchoredDescentHybrid


class LateSmallLoadDescent(AnchoredDescent):
    def __init__(self, context):
        super().__init__(context)
        self.late_alarm = None
        self.late_descent_started = None

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        controller = self.controller
        if controller.stage != "PLACE" or controller._placement_goal is None or controller._repairing:
            self.late_alarm = None
            self.late_descent_started = None
            return scene

        step = controller.total_steps
        if self.late_descent_started is not None:
            if self.descent is not None and step - self.late_descent_started >= 8:
                self.descent = None
                self.abort_descent = True
                self.log("late_small_load_descent_timed_out")
            return scene

        batch = controller.batch_index
        box = controller._target_box_reference or {}
        held = scene.get("held") or {}
        slip = float(held.get("slip_m") or 0)
        identity = held.get("measurement_id")
        generation = held.get("geometry_generation")
        if (
            self.descent is not None or batch in self.descent_attempts or controller.phase_steps <= 5
            or not 1 <= controller.count <= 3 or held.get("count") != controller.count
            or not box.get("anchor_confirmed") or float(box.get("confidence") or 0) < 0.75
            or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.6
            or not held.get("measurement_current") or identity is None or generation is None
            or identity == controller._last_slip_measurement or not 0.004 < slip <= 0.015
        ):
            return scene

        position, rotation = controller._snapshot_pose(observation)
        target, desired_rotation = controller._placement_goal
        error = position - target
        cosine = (np.trace(rotation.T @ desired_rotation) - 1) / 2
        pads = controller._touch(observation)
        history = self.placement_grip
        if (
            not 0.0025 < error[2] <= 0.015 or np.linalg.norm(error[:2]) > 0.002
            or cosine < np.cos(np.deg2rad(1.5)) or len(history) != history.maxlen
            or not all(
                index == batch and 1.0 <= min(force) <= max(force) <= 2.2
                and abs(force[0] - force[1]) <= 0.15
                for index, _, force in history
            )
            or np.ptp([opening for _, opening, _ in history]) > 0.0015
            or not 1.0 <= min(pads) <= max(pads) <= 2.2
        ):
            return scene

        previous = self.late_alarm
        self.late_alarm = (batch, generation, step, identity, float(error[2]))
        if (
            controller._slip_exceedances != 1 or previous is None or previous[:2] != (batch, generation)
            or not 0 < step - previous[2] <= 2 or identity == previous[3] or error[2] >= previous[4]
        ):
            return scene

        self.descent_attempts.add(batch)
        self.late_descent_started = step
        self.descent = (step, float(observation["observation.state"][7]), generation)
        self.log("late_small_load_descent_continues", height_mm=1000 * error[2], alarm_mm=1000 * slip)
        return self.limit_alarm(scene, held, slip)


class LateSmallLoadDescentHybrid(AnchoredDescentHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, AnchoredDescent):
            self.active.controller = LateSmallLoadDescent(context)
            self.active.policy = self.active.controller
