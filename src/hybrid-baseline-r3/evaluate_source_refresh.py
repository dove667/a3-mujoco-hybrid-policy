"""Fuse a checked RGB source-group center into the 2×5 approach."""

import json

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import eval_fast_two_view_deposit_2x5 as placement
import evaluate_unified_candidate as unified
from evaluate_release import main as evaluate_release
from evaluate_scheduled_source_vision import RefinedSourceGoal
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator
from visual_regrasp_goal import PITCH_M


class FiveCookieSourceGoal(RefinedSourceGoal):
    def __init__(self, estimator):
        self.base = estimator
        self.indices = list(range(5))
        self.vision = VisionEstimator(load_config(resource_root() / "configs/cookie_batch.yaml"))

    def observe_reset(self, observation):
        self.base.observe_reset(observation)
        request = {
            "stage": "SELECT", "batch_index": 0, "source_column": 1, "source_start_index": 0,
            "count": 5, "planned_indices": self.indices, "requested_indices": self.indices,
            "taken_indices": [], "placed_indices": [], "force_refit": True,
        }
        group = self.vision.estimate(observation, request)["group"]
        nominal = np.asarray(self.first_group(5)["goal_xyz_m"][:2])
        delta = np.asarray(group["center"][:2]) - nominal
        confidence = float(group["confidence"])
        accepted = (
            confidence >= .55
            and list(map(int, group["indices"])) == self.indices
            and np.isfinite(delta).all()
            and abs(delta[0]) <= .004
            and abs(delta[1]) <= PITCH_M
        )
        if accepted:
            self.base.pose[:2] += delta
        print(json.dumps({"event": "five_cookie_source_refresh", "delta_mm": (delta * 1000).tolist(),
                          "confidence": confidence, "accepted": bool(accepted)}), flush=True)


class RefreshedSourcePolicy(unified.UnifiedPublicPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, placement.RefinedLateralPosePolicy):
            branch.estimator = FiveCookieSourceGoal(branch.estimator)
            branch.geometry.estimator = branch.estimator
        return branch

    def reset(self, context):
        super().reset(context)
        estimator = getattr(self.policy, "estimator", None)
        if isinstance(estimator, FiveCookieSourceGoal):
            estimator.vision.reset(context)


if __name__ == "__main__":
    unified.UnifiedPublicPolicy = RefreshedSourcePolicy
    evaluate_release()
