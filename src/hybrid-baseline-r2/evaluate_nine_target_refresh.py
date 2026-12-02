"""Refresh the target estimate before filling the second column in the 9+1 plan."""

import json
import os

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import evaluate_native
from eval_visual_full_nine_plus_one_2x10 import failure
from evaluate_coverage_pose_gate import ExtendedSecondNine, PoseGatedCoveragePolicy
from v10_leaves_17e0363838a9.two10_source1.perception import VisionEstimator


class DriftAwareNine(ExtendedSecondNine):
    def reset(self, context):
        super().reset(context)
        self.box_vision = VisionEstimator(load_config(resource_root() / "configs/cookie_2x10.yaml"))
        self.box_vision.reset(context)
        self.reset_box = None
        self.checked_second_column = False

    def read_target(self, observation, batch):
        request = {
            "stage": "SELECT" if batch == 0 else "PREPLACE_OBSERVE", "force_refit": True,
            "source_column": 1, "batch_index": batch, "count": 9,
            "target_column": int(batch > 0), "source_start_index": batch * 5,
        }
        return self.box_vision.estimate(observation, request)["target_box"]

    def act(self, observation, task=""):
        if self.control_step == 0:
            self.reset_box = self.read_target(observation, 0)
        return super().act(observation, task)

    def after_first_column(self, observation, task, current_step):
        ready = self.one is not None and failure(self.one, self.one.second_deposit) is None
        if ready and not self.checked_second_column:
            self.checked_second_column = True
            estimate = self.read_target(observation, 2)
            center = np.asarray(estimate["center"][:2])
            pose = np.array([*center, float(estimate["yaw"])])
            initial = np.asarray(self.reset_box["center"][:2])
            displacement = float(np.linalg.norm(center - initial))
            confidence = float(estimate.get("confidence", 0.0))
            accepted = (np.isfinite(pose).all() and confidence >= .65 and .008 <= displacement <= .035)
            if accepted:
                self.target_pose = pose
            print(json.dumps({"event": "target_pose_refresh", "step": current_step, "xy_yaw": pose.tolist(),
                              "displacement_m": displacement, "confidence": confidence,
                              "accepted": bool(accepted)}), flush=True)
        return super().after_first_column(observation, task, current_step)


class RefreshPolicy(PoseGatedCoveragePolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), ExtendedSecondNine):
            branch.geometry = DriftAwareNine(actor, branch.estimator, extended_reach=True)
        return branch


def make_policy():
    return RefreshPolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = RefreshPolicy
    evaluate_native.main()
