"""Test bounded longitudinal fusion of learned and RGB 2×5 source estimates."""

import json

import numpy as np

import evaluate_integrated as evaluation
from eval_fast_two_view_deposit_2x5 import RefinedLateralPosePolicy
from evaluate_source_refresh import FiveCookieSourceGoal
from visual_regrasp_goal import PITCH_M


class BoundedSourceFusion(FiveCookieSourceGoal):
    def observe_reset(self, observation):
        self.base.observe_reset(observation)
        request = {
            "stage": "SELECT", "batch_index": 0, "source_column": 1,
            "source_start_index": 0, "count": 5, "planned_indices": self.indices,
            "requested_indices": self.indices, "taken_indices": [],
            "placed_indices": [], "force_refit": True,
        }
        group = self.vision.estimate(observation, request)["group"]
        nominal = np.asarray(self.first_group(5)["goal_xyz_m"][:2])
        difference = np.asarray(group["center"][:2]) - nominal
        yaw = self.base.pose[2]
        along = np.array([-np.sin(yaw), np.cos(yaw)])
        confidence = float(group["confidence"])
        accepted = (
            confidence >= .55 and list(map(int, group["indices"])) == self.indices
            and np.isfinite(difference).all() and np.isfinite(yaw)
        )
        shift_m = 0.0
        if accepted:
            shift_m = float(np.clip(np.dot(difference, along) / 3, -PITCH_M / 2, PITCH_M / 2))
            self.base.pose[:2] += shift_m * along
        print(json.dumps({
            "event": "bounded_source_fusion", "rgb_difference_mm": (difference * 1000).tolist(),
            "longitudinal_shift_mm": shift_m * 1000, "confidence": confidence,
            "accepted": bool(accepted),
        }), flush=True)


class FusionPolicy(evaluation.IntegratedPolicy):
    def __init__(self, checkpoint, _device):
        super().__init__(checkpoint, "cpu")

    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, RefinedLateralPosePolicy):
            branch.estimator = BoundedSourceFusion(branch.estimator)
            branch.geometry.estimator = branch.estimator
        return branch

    def reset(self, context):
        super().reset(context)
        estimator = getattr(self.policy, "estimator", None)
        if isinstance(estimator, BoundedSourceFusion):
            estimator.vision.reset(context)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = FusionPolicy
    evaluation.main()
