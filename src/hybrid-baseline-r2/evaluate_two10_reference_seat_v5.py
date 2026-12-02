"""Keep the wrist attitude at final descent when a prior release supports a safer height."""

import numpy as np

from evaluate_integrated_carry_release import CombinedTwo10ReleaseHybrid
from evaluate_joint_transfer import IntegratedJointTransfer
from evaluate_two10_final_seat import GuardedFinalSeat, corroborated_occupancy
from v10_leaves_17e0363838a9.two10_inner.rule_controller import gap_from_opening, opening_from_gap


class ReferenceSeat(GuardedFinalSeat):
    def __init__(self, context):
        super().__init__(context)
        self.release_height = None
        self.last_open_batch = None
        self.reference_seat_batch = None
        self.release_clear_steps = 0
        self.disengagement_target = None
        self.native_act = self.controller.act
        self.controller.act = self.observe_opening

    def observe_opening(self, observation, scene):
        control = self.controller
        previous_stage = control.stage
        if previous_stage == "OPEN" and self.reference_seat_batch == control.batch_index:
            return self.release_at_reference_height(observation, scene)
        action = self.native_act(observation, scene)
        batch = control.batch_index
        if previous_stage == "PLACE" and control.stage == "OPEN" and not control._repairing:
            position, _ = control._snapshot_pose(observation)
            self.release_height = float(position[2])
            self.last_open_batch = batch
            self.log("observe_release_height", batch=batch, height_m=self.release_height)
            if batch == self.reference_seat_batch:
                actual_opening = float(observation["observation.state"][7])
                control._release_goal = opening_from_gap(gap_from_opening(actual_opening) + 0.006)
        return action

    def release_at_reference_height(self, observation, scene):
        control = self.controller
        control.total_steps += 1
        control.phase_steps += 1
        control._obs, control._scene = observation, scene
        opening = float(observation["observation.state"][7])
        control.actual_opening = opening
        pads = control._touch(observation)
        if max(pads) > 8 or control.phase_steps >= 150:
            control._finish_unknown("reference release blocked before both fingertips cleared")
            return control._hold()

        control.opening = min(control._release_goal, max(control.opening, opening) + 0.015)
        target = control._put_position
        speed, tolerance, force_limit, dwell = 0.0008, 0.0025, 0.12, 3
        if self.disengagement_target is None and control.phase_steps >= 43:
            self.disengagement_target = self.inward_release_target(observation, opening, pads)
        if self.disengagement_target is not None:
            target = self.disengagement_target
            speed, tolerance, force_limit, dwell = 0.001, 0.0007, 0.25, 8
        action, reached = control._servo(observation, target, control._put_rotation, speed, tolerance=tolerance)
        clear = reached and max(pads) < force_limit and abs(opening - control._release_goal) < 0.012
        self.release_clear_steps = self.release_clear_steps + 1 if clear else 0
        if self.release_clear_steps >= dwell:
            position, _ = control._snapshot_pose(observation)
            control._retract = position + [0, 0, 0.045]
            control._motion_verify_samples = control._motion_valid_samples = 0
            control._advance("RETRACT")
        return action

    def inward_release_target(self, observation, opening, pads):
        control = self.controller
        box = control._target_box_reference or {}
        if (
            not box.get("anchor_confirmed") or not box.get("visible") or box.get("occluded")
            or float(box.get("confidence") or 0) < 0.68 or box.get("center") is None
            or box.get("yaw") is None or not 0.25 <= max(pads) <= 0.7 or min(pads) >= 0.12
            or abs(opening - control._release_goal) >= 0.012
        ):
            return None
        position, _ = control._snapshot_pose(observation)
        yaw = float(box["yaw"])
        cross = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        distance = float((position - np.asarray(box["center"])) @ cross)
        if not 0.010 <= abs(distance) <= 0.028:
            return None
        goal = position - np.sign(distance) * 0.002 * cross
        self.log("inward_release_disengagement", landing_m=goal.tolist(), side_distance_mm=1000 * distance)
        return goal

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        control = self.controller
        batch = control.batch_index
        if control.stage == "PLACE" and control.phase_steps <= 1 and batch == len(control.batch_sizes) - 1:
            self.log("check_reference_height_descent", batch=batch, previous_open=self.last_open_batch,
                     height_m=self.release_height, planned_sizes=control.batch_sizes,
                     base_contact_height_m=self.contact_height,
                     grip=[(index, opening, list(force)) for index, opening, force in self.descent_grip])

        if (
            control.stage != "PLACE" or control.phase_steps > 1 or control._placement_goal is None
            or control._repairing or self.final_seat_started or self.reference_seat_batch == batch
            or batch != len(control.batch_sizes) - 1 or self.last_open_batch != batch - 1
            or self.release_height is None or control.count < 7 or self.contact_height is not None
        ):
            return scene

        held = scene.get("held") or {}
        box = control._target_box_reference or {}
        if (
            held.get("measurement_current") or held.get("slip_m") is not None
            or held.get("count") != control.count or float(held.get("count_confidence") or 0) < 0.65
            or not box.get("anchor_confirmed") or not box.get("visible") or box.get("occluded")
            or float(box.get("confidence") or 0) < 0.68
            or not corroborated_occupancy(scene.get("target_occupancy"), sum(control.batch_sizes[:-1]))
        ):
            return scene

        grip = self.descent_grip
        if (
            len(grip) < 4 or np.ptp([opening for _, opening, _ in grip]) > 0.0015
            or not all(index == batch and 1.1 <= min(pads) <= max(pads) <= 1.85
                       and abs(pads[0] - pads[1]) <= 0.20 for index, _, pads in grip)
        ):
            return scene

        position, rotation = control._snapshot_pose(observation)
        target, target_rotation = control._placement_goal
        offset = position - target
        alignment = float((np.trace(rotation.T @ target_rotation) - 1) / 2)
        height_delta = self.release_height - float(target[2])
        if (
            not 0.0045 <= height_delta <= 0.010 or not 0.045 <= offset[2] <= 0.075
            or np.linalg.norm(offset[:2]) > 0.0025
            or not np.cos(np.deg2rad(5)) <= alignment < np.cos(np.deg2rad(2))
        ):
            return scene

        landing = position.copy()
        landing[2] = self.release_height
        control._placement_goal = (landing, rotation.copy())
        self.reference_seat_batch = batch
        self.log("reference_height_final_set_down", batch=batch, landing_m=landing.tolist(),
                 height_delta_mm=1000 * height_delta)
        return scene


class IntegratedReferenceSeat(IntegratedJointTransfer):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active, CombinedTwo10ReleaseHybrid):
            standard = self.active.active
            if isinstance(standard.controller, GuardedFinalSeat):
                standard.controller = ReferenceSeat(context)
                standard.policy = standard.controller
