"""Preserve a short payload's lift-time upright axis through final placement."""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.sim.model import build_model

import evaluate_cross_column as evaluation
from evaluate_two10_bounded_supported_release import BoundedSupportedRelease
from v10_leaves_17e0363838a9.two5_inner.observation_path import PublicPathIK


class ShortBatchUpright(BoundedSupportedRelease):
    def __init__(self, context):
        super().__init__(context)
        self.lift_reference = None
        self.upright_target = None
        self.upright_checked = False

    def act(self, observation, task=""):
        controller = self.controller
        if controller.batch_index != 3 or controller.count != 2:
            return super().act(observation, task)
        opening = float(observation["observation.state"][7])
        pads = controller._touch(observation)
        holding = 0.9 <= min(pads) <= max(pads) <= 2.7
        if (
            self.lift_reference is None and controller.stage == "LIFT" and holding
            and not self.upright_checked
        ):
            _, rotation = controller._snapshot_pose(observation)
            self.lift_reference = (rotation[2].copy(), opening)
            self.log("short_upright_reference_latched", opening=opening)
        if (
            self.lift_reference is not None and controller.stage in ("LIFT", "TRANSPORT")
            and (not holding or abs(opening - self.lift_reference[1]) > 0.004)
        ):
            self.lift_reference = None
            self.upright_target = None
            self.upright_checked = True
            self.log("short_upright_reference_lost", opening=opening)
        return super().act(observation, task)

    def place_pose(self, scene, clearance=0.0):
        point, rotation = super().place_pose(scene, clearance)
        controller = self.controller
        if controller.stage != "TRANSPORT" or self.lift_reference is None:
            return point, rotation
        if self.upright_target is not None:
            landing, corrected = self.upright_target
            return landing + [0, 0, clearance], corrected
        if self.upright_checked or not self.turn_started or clearance <= 0:
            return point, rotation

        observation = controller._obs
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        if np.linalg.norm(point - wrist) > 0.024:
            return point, rotation
        predicted_up = rotation @ self.lift_reference[0]
        upright = np.array([0.0, 0.0, 1.0])
        angle = float(np.arccos(np.clip(predicted_up @ upright, -1, 1)))
        if not np.deg2rad(12) <= angle <= np.deg2rad(35):
            return point, rotation
        center_tool = np.asarray(controller._held_center_local, dtype=float)
        if center_tool.shape != (3,) or not np.isfinite(center_tool).all():
            return point, rotation
        self.upright_checked = True
        axis = np.cross(predicted_up, upright)
        corrected = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix() @ rotation
        hover = point + (rotation - corrected) @ center_tool
        landing = hover - [0, 0, clearance]
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        checker = PublicPathIK(build_model(config, scene="cookie_transfer").model, config)
        path = checker.check_ik_path(observation, [
            {"name": "hover", "position": hover, "rotation": corrected},
            {"name": "place", "position": landing, "rotation": corrected},
        ], position_tolerance_m=0.0025, rotation_tolerance_rad=0.04)
        self.log("short_upright_path", predicted_tilt_deg=float(np.rad2deg(angle)), **path)
        if path["state"] == "reachable":
            self.upright_target = (landing, corrected)
            return hover, corrected
        return point, rotation


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {
        "baseline": BoundedSupportedRelease, "candidate": ShortBatchUpright,
    }[variant]
    evaluation.main()
