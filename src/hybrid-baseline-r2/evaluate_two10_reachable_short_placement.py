"""Try a center-preserving yaw adjustment when a short loaded transfer stalls."""

import numpy as np
from scipy.spatial.transform import Rotation

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.sim.model import build_model

import evaluate_cross_column as evaluation
from evaluate_two10_short_load_turn_at_target import ShortLoadTurnAtTarget
from v10_leaves_17e0363838a9.two5_inner.observation_path import PublicPathIK


class ReachableShortPlacement(ShortLoadTurnAtTarget):
    def __init__(self, context):
        super().__init__(context)
        self.nominal_place_pose = self.controller._place_pose
        self.controller._place_pose = self.place_pose
        self.placement_trials = set()
        self.adjustment = None
        self.nominal_ik = None

    def place_pose(self, scene, clearance=0.0):
        controller = self.controller
        target, rotation = self.nominal_place_pose(scene, clearance)
        batch = controller.batch_index
        if self.adjustment is not None and self.adjustment[0] == batch:
            _, adjustment, center_tool = self.adjustment
            corrected = adjustment @ rotation
            return target + (rotation - corrected) @ center_tool, corrected
        if (
            controller.stage != "TRANSPORT" or not 1 <= controller.count <= 3
            or not self.turn_started or self.pending is not None or batch in self.placement_trials
            or controller.total_steps - controller._last_progress < 12
            or controller._held_center_local is None
        ):
            return target, rotation
        obs = controller._obs
        position = np.asarray(obs["observation.eef_pose"][:3], dtype=float)
        pads = controller._touch(obs)
        if np.linalg.norm(target - position) > 0.018 or not 0.9 <= min(pads) <= max(pads) <= 4.0:
            return target, rotation

        self.placement_trials.add(batch)
        if self.nominal_ik is None:
            config = load_config(resource_root() / "configs/cookie_batch.yaml")
            model = build_model(config, scene="cookie_transfer").model
            self.nominal_ik = PublicPathIK(model, config)

        center_tool = np.asarray(controller._held_center_local, dtype=float).copy()
        placement_height = np.array([0.0, 0.0, clearance])
        for degrees in (0, -5, 5, -10, 10):
            adjustment = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
            corrected = adjustment @ rotation
            hover = target + (rotation - corrected) @ center_tool
            waypoints = [
                {"name": "hover", "position": hover, "rotation": corrected},
                {"name": "place", "position": hover - placement_height, "rotation": corrected},
            ]
            outcome = self.nominal_ik.check_ik_path(
                obs, waypoints, position_tolerance_m=0.0025, rotation_tolerance_rad=0.04,
            )
            self.log("short_placement_yaw_check", degrees=degrees, state=outcome["state"])
            if outcome["state"] == "reachable":
                if degrees:
                    self.adjustment = batch, adjustment, center_tool
                    controller._waypoint_reached()
                    self.log("short_placement_yaw_selected", degrees=degrees,
                             hover_error_mm=1000 * outcome["max_position_error_m"])
                return hover, corrected
        return target, rotation

    def act(self, observation, task=""):
        if self.controller.stage not in ("TRANSPORT", "PLACE"):
            self.adjustment = None
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.CrossColumnVisual = ReachableShortPlacement
    evaluation.main()
