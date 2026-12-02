"""Test an elevated release when the gripper base would hit an occupied column."""

import numpy as np
from check_public_placement_sweep import protected_columns
from evaluate_two10_late_small_load_descent import LateSmallLoadDescent, LateSmallLoadDescentHybrid
from locate_public_base_contact import base_contact_height
from v10_leaves_17e0363838a9.two5_inner.observation_path import PathFeasibility


class BaseClearanceRelease(LateSmallLoadDescent):
    def __init__(self, context):
        super().__init__(context)
        self.path_checker = None
        self.checked_descent = False
        self.contact_height = None
        self.elevated_batches = set()

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        control = self.controller
        if control.stage != "PLACE" or control._placement_goal is None or control._repairing:
            self.checked_descent = False
            self.contact_height = None
            return scene
        batch = control.batch_index
        if batch in self.elevated_batches or self.descent is not None:
            return scene

        box = control._target_box_reference or {}
        if not box.get("visible") or box.get("occluded") or float(box.get("confidence") or 0) < 0.72:
            return scene
        position, rotation = control._snapshot_pose(observation)
        target, desired_rotation = control._placement_goal
        if not self.checked_descent:
            occupied = protected_columns(scene.get("target_occupancy"))
            if not occupied:
                return scene
            self.checked_descent = True
            if self.path_checker is None:
                self.path_checker = PathFeasibility(control.config)
            self.contact_height = base_contact_height(
                self.path_checker, observation, target, desired_rotation, box, occupied,
            )
            self.log("base_clearance_path_checked", batch=batch, contact_height_m=self.contact_height)

        if self.contact_height is None:
            return scene
        clearance = position[2] - self.contact_height
        if not 0.012 <= clearance <= 0.020 or np.linalg.norm((position - target)[:2]) > 0.004:
            return scene
        held = scene.get("held") or {}
        pads = control._touch(observation)
        wrist_alignment = (np.trace(rotation.T @ desired_rotation) - 1) / 2
        if (
            held.get("count") != control.count or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.65 or held.get("slip_m") is None
            or float(held["slip_m"]) > 0.0025 or not 1.0 <= min(pads) <= max(pads) <= 2.2
            or abs(pads[0] - pads[1]) > 0.2 or wrist_alignment < np.cos(np.deg2rad(5))
        ):
            return scene

        across_box = np.array([np.cos(box["yaw"]), np.sin(box["yaw"]), 0.0])
        local_x = float((position - np.asarray(box["center"])) @ across_box)
        if abs(local_x) < 0.010:
            return scene
        inward = -np.copysign(0.002, local_x) * across_box
        control._placement_goal = (position + inward, rotation.copy())
        self.elevated_batches.add(batch)
        self.log("base_clearance_release_started", batch=batch, clearance_mm=float(clearance * 1000),
                 goal_m=control._placement_goal[0].tolist())
        return scene


class BaseClearanceReleaseHybrid(LateSmallLoadDescentHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, LateSmallLoadDescent):
            self.active.controller = BaseClearanceRelease(context)
            self.active.policy = self.active.controller
