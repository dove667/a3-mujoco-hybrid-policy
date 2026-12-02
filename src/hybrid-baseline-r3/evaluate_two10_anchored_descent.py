"""Test continued descent during early RGB alarms with a stable, aligned grip."""

import numpy as np
from evaluate_two10_near_seat_release import NearSeatRelease, NearSeatReleaseHybrid


class AnchoredDescent(NearSeatRelease):
    def __init__(self, context):
        super().__init__(context)
        self.descent = None
        self.descent_attempts = set()
        self.last_placement_alarm = None
        self.abort_descent = False
        self.servo_before_descent_guard = self.controller._servo
        self.controller._servo = self.guarded_descent_servo

    def guarded_descent_servo(self, *args, **kwargs):
        controller = self.controller
        if self.abort_descent and controller.stage == "PLACE":
            controller._start_source_recovery("anchored descent grip or alignment changed", carrying=True)
            return controller._hold(), False
        return self.servo_before_descent_guard(*args, **kwargs)

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        controller = self.controller
        self.abort_descent = False
        if controller.stage != "PLACE" or controller._placement_goal is None or controller._repairing:
            self.descent = None
            self.last_placement_alarm = None
            return scene

        batch = controller.batch_index
        step = controller.total_steps
        opening = float(observation["observation.state"][7])
        position, rotation = controller._snapshot_pose(observation)
        target, desired_rotation = controller._placement_goal
        error = position - target
        cosine = (np.trace(rotation.T @ desired_rotation) - 1) / 2
        aligned = (
            np.linalg.norm(error[:2]) <= 0.0025
            and cosine >= np.cos(np.deg2rad(1.5))
            and -0.0025 <= error[2] <= controller._clearance
        )
        pads = controller._touch(observation)
        balanced = 1.0 <= min(pads) <= max(pads) <= 2.2 and abs(pads[0] - pads[1]) <= 0.15
        held = scene.get("held") or {}
        slip = float(held.get("slip_m") or 0)
        if self.descent is not None:
            started, initial_opening, generation = self.descent
            if (
                step - started >= 30 or not aligned or not balanced
                or abs(opening - initial_opening) > 0.0015
                or held.get("geometry_generation") != generation
            ):
                self.descent = None
                self.abort_descent = True
                self.log("anchored_descent_stopped", elapsed_steps=step - started)
                return scene
            return self.limit_alarm(scene, held, slip)

        box = controller._target_box_reference or {}
        generation = held.get("geometry_generation")
        identity = held.get("measurement_id")
        confidence = float(held.get("pose_confidence") or 0)
        if (
            batch in self.descent_attempts or not aligned or not balanced
            or controller.phase_steps > 5 or error[2] < 0.020
            or not box.get("anchor_confirmed") or float(box.get("confidence") or 0) < 0.75
            or held.get("measurement_current") is not True or identity is None or generation is None
            or held.get("count") != controller.count or float(held.get("count_confidence") or 0) < 0.65
            or confidence < 0.6 or not 0.004 < slip <= 0.010
            or identity == controller._last_slip_measurement
        ):
            return scene

        previous = self.last_placement_alarm
        self.last_placement_alarm = (batch, generation, step, opening, confidence)
        if (
            controller._slip_exceedances != 1 or previous is None or previous[:2] != (batch, generation)
            or step - previous[2] > 2 or abs(opening - previous[3]) > 0.0015 or previous[4] < 0.75
        ):
            return scene

        self.descent_attempts.add(batch)
        self.descent = (step, opening, generation)
        self.log("anchored_descent_continues", height_mm=1000 * error[2], alarm_mm=1000 * slip)
        return self.limit_alarm(scene, held, slip)

    @staticmethod
    def limit_alarm(scene, held, slip):
        if slip <= 0.004:
            return scene
        return {**scene, "held": {**held, "slip_m": 0.003}}


class AnchoredDescentHybrid(NearSeatReleaseHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, NearSeatRelease):
            self.active.controller = AnchoredDescent(context)
            self.active.policy = self.active.controller
