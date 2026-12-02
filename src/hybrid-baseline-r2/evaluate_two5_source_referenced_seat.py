"""Use the observed grasp reference to check the second set-down."""

import json

import numpy as np

from evaluate_integrated_local_gap import IntegratedLocalGap
from evaluate_two5_first_descent_clearance import FirstDescentClearance


def correction_across_row(target, rotation, center_tool, box, slot_x):
    yaw = float(box["yaw"])
    across = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    payload = target + rotation @ center_tool - np.asarray(box["center"])
    return float(payload @ across - slot_x), across


class SourceReferencedSeat:
    def __init__(self, control):
        self.control = control
        self.native_act = control.act
        self.native_servo = control._servo
        self.grasp = None
        self.first_release_height = None
        self.hover = None
        self.adjusted = False
        control.act = self.act
        control._servo = self.servo

    def act(self, observation, scene):
        control = self.control
        before = control.stage
        batch = control.batch_index
        if before == "PLACE" and batch == 1:
            self.adjust_if_observed(observation, scene)
        action = self.native_act(observation, scene)
        if before == "PLACE" and control.stage == "OPEN" and batch == 0:
            self.first_release_height = float(observation["observation.eef_pose"][2])
        if before == "CLOSE" and control.stage == "TRIAL_LIFT" and batch == 1:
            self.observe_grasp(observation, scene)
        return action

    def observe_grasp(self, observation, scene):
        pads = self.control._touch(observation)
        entry = scene.get("group") or {}
        center = np.asarray(entry.get("center"), dtype=float)
        selected = np.asarray(self.control._selected_center, dtype=float)
        if (
            center.shape != (3,) or selected.shape != (3,)
            or not np.isfinite(center).all() or not np.isfinite(selected).all()
            or float(entry.get("confidence") or 0) < 0.30
            or np.linalg.norm(center - selected) > 0.002
            or not 1.1 <= min(pads) <= max(pads) <= 1.9 or abs(pads[0] - pads[1]) > 0.20
        ):
            self.grasp = None
            return
        wrist, rotation = self.control._snapshot_pose(observation)
        self.grasp = (rotation.T @ ((center + selected) / 2 - wrist),
                      float(observation["observation.state"][7]))

    def adjust_if_observed(self, observation, scene):
        control = self.control
        if (
            self.adjusted or control.phase_steps > 1 or control._placement_goal is None
            or self.grasp is None or self.first_release_height is None or control.count != 5
            or control._repairing
        ):
            return
        box = scene.get("target_box") or {}
        held = scene.get("held") or {}
        entries = scene.get("target_occupancy") or {}
        occupied, empty = entries.get("0", {}), entries.get("1", {})
        pads = control._touch(observation)
        rel, opening = self.grasp
        if (
            not box.get("anchor_confirmed") or not box.get("visible") or box.get("occluded")
            or float(box.get("confidence") or 0) < 0.75
            or occupied.get("count") != 5 or empty.get("count") != 0
            or empty.get("bounds") is not None
            or any(entry.get("occluded") or not entry.get("excludes_held")
                   or float(entry.get("confidence") or 0) < 0.60 for entry in (occupied, empty))
            or held.get("count") != 5 or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) >= 0.65
            or not 1.1 <= min(pads) <= max(pads) <= 1.9 or abs(pads[0] - pads[1]) > 0.22
            or abs(float(observation["observation.state"][7]) - opening) > 0.0015
        ):
            return
        position, rotation = control._snapshot_pose(observation)
        target, _ = control._placement_goal
        slot_x = float(np.unique(control.slots[:, 0])[1])
        error, across = correction_across_row(target, rotation, rel, box, slot_x)
        raised_height = self.first_release_height + 0.014 - float(target[2])
        if not (0.008 <= error <= 0.018 and 0 <= raised_height <= 0.006
                and 0.060 <= position[2] - target[2] <= 0.078):
            return

        landing = target.copy() - error * across
        landing[2] += raised_height
        hover = landing.copy()
        hover[2] = position[2]
        self.hover = (hover, rotation.copy())
        control._placement_goal = (landing, rotation.copy())
        self.adjusted = True
        print(json.dumps({
            "event": "source_referenced_second_seat", "step": control.total_steps,
            "inward_mm": 1000 * error, "wrist_goal_m": landing.tolist(),
        }), flush=True)

    def servo(self, observation, target, rotation, *args, **kwargs):
        control = self.control
        if control.stage != "PLACE" or self.hover is None:
            return self.native_servo(observation, target, rotation, *args, **kwargs)
        pads = control._touch(observation)
        if not 0.85 <= min(pads) <= max(pads) <= 8:
            control._start_source_recovery("second-seat centering lost stable grip", carrying=True)
            self.hover = None
            return control._hold(), False
        action, reached = self.native_servo(observation, *self.hover, 0.003)
        if reached:
            self.hover = None
            control._metric = None
            control._last_progress = control.total_steps
        return action, False


class IntegratedSourceReferencedSeat(IntegratedLocalGap):
    def reset(self, context):
        super().reset(context)
        actor = getattr(self.active, "controller", None)
        if isinstance(actor, FirstDescentClearance):
            SourceReferencedSeat(actor.controller)
