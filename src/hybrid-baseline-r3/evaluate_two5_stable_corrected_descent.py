"""Finish a corrected second placement only while the observed grasp stays stable."""

from collections import deque

import numpy as np
from evaluate_two5_airborne_recheck import SLIP_REASON
from evaluate_two5_corroborated_box_row import CorroboratedBoxRow, CorroboratedBoxRowHybrid


class StableCorrectedDescent(CorroboratedBoxRow):
    def __init__(self, context, front_row):
        super().__init__(context, front_row)
        self.grip_history = deque(maxlen=5)
        self.previous_alarm = None
        self.followthrough = None
        self.abort_followthrough = False
        self.followthrough_used = False

    @staticmethod
    def stable_grip(pads):
        return 1.0 <= min(pads) <= max(pads) <= 2.2 and abs(pads[0] - pads[1]) <= 0.2

    def estimate(self, observation, request):
        scene = super().estimate(observation, request)
        controller = self.controller
        if controller.stage != "PLACE" or controller.batch_index != 1 or controller._repairing:
            self.grip_history.clear()
            self.previous_alarm = None
            self.followthrough = None
            self.abort_followthrough = False
            return scene

        pads = controller._touch(observation)
        opening = float(observation["observation.state"][7])
        self.grip_history.append((opening, tuple(pads)))
        step = len(self.trace)
        held = scene.get("held") or {}
        if self.followthrough is not None:
            started, initial_opening = self.followthrough
            if step - started >= 20 or abs(opening - initial_opening) > 0.003 or not self.stable_grip(pads):
                self.abort_followthrough = True
                return scene
            return {**scene, "held": {**held, "slip_m": 0.0}}

        identity = held.get("measurement_id")
        generation = held.get("geometry_generation")
        slip = float(held.get("slip_m") or 0)
        center = np.asarray(held.get("center_tool"), dtype=float)
        if (
            self.followthrough_used or self.row_correction is None or self.row_correction[0] != 1
            or controller._placement_goal is None or not held.get("measurement_current")
            or held.get("count") != controller.count or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.6 or not 0.004 < slip <= 0.009
            or identity is None or generation is None or center.shape != (3,) or not np.isfinite(center).all()
        ):
            return scene

        previous = self.previous_alarm
        self.previous_alarm = (step, identity, generation, center)
        if (
            controller._slip_exceedances != 1 or previous is None or previous[0] != step - 1
            or previous[1] == identity or previous[2] != generation or np.linalg.norm(center - previous[3]) > 0.0015
            or len(self.grip_history) != self.grip_history.maxlen
            or not all(self.stable_grip(force) for _, force in self.grip_history)
            or np.ptp([value for value, _ in self.grip_history]) > 0.0015
        ):
            return scene

        position, wrist_rotation = controller._snapshot_pose(observation)
        target, target_rotation = controller._placement_goal
        shift = self.row_correction[1]
        corrected_target = target + shift
        error = position - corrected_target
        original_horizontal = np.linalg.norm((position - target)[:2])
        corrected_horizontal = np.linalg.norm(error[:2])
        orientation_cos = (np.trace(wrist_rotation.T @ target_rotation) - 1.0) / 2.0
        if (
            not 0.008 < error[2] <= 0.032 or original_horizontal > 0.004 or corrected_horizontal > 0.007
            or orientation_cos < np.cos(np.deg2rad(4)) or not 0.001 <= np.linalg.norm(shift) <= 0.004
        ):
            self.log("stable_corrected_descent_geometry_declined", height_mm=1000 * error[2],
                     original_horizontal_mm=1000 * original_horizontal,
                     corrected_horizontal_mm=1000 * corrected_horizontal,
                     attitude_error_deg=float(np.degrees(np.arccos(np.clip(orientation_cos, -1, 1)))))
            return scene

        controller._placement_goal = (corrected_target, target_rotation)
        self.followthrough_used = True
        self.followthrough = (step, opening)
        self.log("stable_corrected_descent_started", height_mm=1000 * error[2], shift_mm=1000 * np.linalg.norm(shift))
        return {**scene, "held": {**held, "slip_m": 0.0}}

    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        if self.abort_followthrough and self.controller.stage == "PLACE":
            self.abort_followthrough = False
            self.original_recovery(SLIP_REASON, carrying=True)
            return self.controller._hold(), False
        return super().pause_transport(observation, target, rotation, *args, **kwargs)


class StableCorrectedDescentHybrid(CorroboratedBoxRowHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, CorroboratedBoxRow):
            self.close()
            self.controller = StableCorrectedDescent(context, lambda: self.initial_y)
            self.policy = self.controller
