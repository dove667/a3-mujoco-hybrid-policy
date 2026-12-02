"""Refine the second nine-cookie grasp from public RGB just before descent."""

import json

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import evaluate_native
from bench_narrow_single_grasp import NarrowSingleTransfer
from observation_policy import ObservationPolicy
from v10_leaves_17e0363838a9.two10_source1.perception import VisionEstimator

DEEP_IDS = list(range(10, 19))
SOURCE_PITCH_M = 0.008827


class DeepRGBTransfer(NarrowSingleTransfer):
    def reset(self, context):
        super().reset(context)
        self.vision = VisionEstimator(load_config(resource_root() / "configs/cookie_2x10.yaml"))
        self.vision.reset(context)
        self.deep_readout = None

    def after_first_column(self, observation, task, current_step):
        nine = self.second_nine
        if self.deep_readout is None and nine is not None and nine.pick.geometry.phase == "descend":
            self.refresh_deep_goal(nine, observation, current_step)
        return super().after_first_column(observation, task, current_step)

    def refresh_deep_goal(self, nine, observation, step):
        request = {
            "stage": "SELECT", "batch_index": 2, "source_column": 1, "source_extraction_seq": 2,
            "source_start_index": 10, "count": 9, "planned_indices": DEEP_IDS,
            "requested_indices": DEEP_IDS, "taken_indices": list(range(10)),
            "placed_indices": list(range(10)),
        }
        group = self.vision.estimate(observation, request)["group"]
        predicted_y = float(group["center"][1])
        original_y = float(nine.pick.goal[1])
        confidence = float(group["confidence"])
        accepted = (np.isfinite(predicted_y) and confidence >= 0.30
                    and abs(predicted_y - original_y) <= SOURCE_PITCH_M
                    and list(map(int, group["indices"])) == DEEP_IDS)
        if accepted:
            goal = nine.pick.goal.copy()
            goal[1] = predicted_y
            nine.pick.goal = goal
            nine.pick.geometry.goal = goal
        self.deep_readout = {"step": step, "original_y_m": original_y, "rgb_y_m": predicted_y,
                             "confidence": confidence, "accepted": bool(accepted)}
        print(json.dumps({"event": "deep_rgb_refresh", **self.deep_readout}), flush=True)


class DeepRGBPolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if task == "2x10" and column == 1 and first_grasp == 9:
            branch.geometry = DeepRGBTransfer(actor, branch.estimator, extended_reach=True)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = DeepRGBPolicy
    evaluate_native.main()
