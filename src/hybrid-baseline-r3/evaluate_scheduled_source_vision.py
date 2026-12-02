"""Use public RGB to refine the first source group for scheduled grasps."""

import json

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import evaluate_native
from observation_policy import ObservationPolicy
from scheduled_transfer_2x10 import ScheduledTransferGrasp
from v10_leaves_17e0363838a9.two10_source1.perception import VisionEstimator
from visual_regrasp_goal import PITCH_M


class RefinedSourceGoal:
    def __init__(self, estimator, count):
        self.base = estimator
        self.indices = list(range(count))
        self.vision = VisionEstimator(load_config(resource_root() / "configs/cookie_2x10.yaml"))

    def observe_reset(self, observation):
        self.base.observe_reset(observation)
        request = {
            "stage": "SELECT", "batch_index": 0, "source_column": 1, "source_extraction_seq": 0,
            "source_start_index": 0, "count": len(self.indices), "planned_indices": self.indices,
            "requested_indices": self.indices, "taken_indices": [], "placed_indices": [],
        }
        group = self.vision.estimate(observation, request)["group"]
        original = np.asarray(self.first_group(len(self.indices))["goal_xyz_m"][:2])
        delta = np.asarray(group["center"][:2]) - original
        confidence = float(group["confidence"])
        accepted = (confidence >= 0.30 and list(map(int, group["indices"])) == self.indices
                    and np.isfinite(delta).all() and np.max(np.abs(delta)) <= PITCH_M)
        if accepted:
            self.base.pose[:2] += delta
        print(json.dumps({"event": "first_source_rgb_refresh", "delta_xy_m": delta.tolist(),
                          "confidence": confidence, "accepted": bool(accepted)}), flush=True)

    @property
    def pose(self):
        return self.base.pose

    def first_group(self, count=5):
        return self.base.first_group(count)

    def predict(self, observation):
        return self.base.predict(observation)


class ScheduledSourcePolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), ScheduledTransferGrasp):
            branch.estimator = RefinedSourceGoal(branch.estimator, first_grasp)
            branch.geometry.estimator = branch.estimator
        return branch

    def reset(self, context):
        super().reset(context)
        estimator = getattr(self.policy, "estimator", None)
        if isinstance(estimator, RefinedSourceGoal):
            estimator.vision.reset(context)


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = ScheduledSourcePolicy
    evaluate_native.main()
