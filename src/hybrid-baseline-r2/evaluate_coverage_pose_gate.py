"""Test a visual clearance gate and the deeper nine-cookie approach envelope."""

import json
import os

import numpy as np
import torch

import evaluate_native
from complementary_batch_controller import SOURCE_PITCH_M
from eval_visual_four_deposits_2x10 import FullPlanPolicy
from eval_visual_full_nine_plus_one_2x10 import failure
from eval_visual_nine_plus_one_2x10 import ObservedNineTransfer
from evaluate_coverage_candidate import CoveragePolicy, DiagnosedBoundedFinalGrasp, FourthGroupGrasp, FourTransferReach
from evaluate_four_transfer_target import FourTransferTargetPolicy
from fit import LABEL_CENTER, LABEL_SCALE
from fit_two_view_lateral import full_crop, left_crop, model_input
from fit_two_view_target_2x10 import TwoViewTargetPose
from instruction_policy import ROOT


class GatedClearancePlacement(FourTransferTargetPolicy):
    def __init__(self, actor, geometry, estimator, target_weights, two_view_weights):
        super().__init__(actor, geometry, estimator, target_weights, None)
        self.clearance_head = TwoViewTargetPose().eval()
        weights = torch.load(two_view_weights, map_location="cpu", weights_only=True)
        self.clearance_head.load_state_dict(weights)

    def reset(self, context):
        super().reset(context)
        self.inward = None
        self.corrected = set()

    @torch.inference_mode()
    def compare_target_pose(self, observation):
        front = observation["observation.images.front"][:, :, ::-1]
        wrist = observation["observation.images.left_wrist"][:, :, ::-1]
        fused = self.clearance_head(model_input([full_crop(front)]), model_input([left_crop(wrist)]))[0].numpy()
        fused = fused * LABEL_SCALE + LABEL_CENTER
        yaw = self.geometry.target_pose[2]
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        disagreement = float((self.geometry.target_pose[:2] - fused[:2]) @ axis)
        shift = -0.005 if np.isfinite(disagreement) and disagreement >= 0.003 else 0.
        self.inward = np.array([*(axis * shift), 0.])
        print(json.dumps({"event": "clearance_pose_check", "lateral_disagreement_m": disagreement,
                          "inward_correction_m": shift}), flush=True)

    def act(self, observation, task=""):
        initial = self.control_step == 0
        action = super().act(observation, task)
        if initial:
            self.compare_target_pose(observation)
        second = self.geometry.second
        for deposit in (self.geometry.placement, second.second_deposit if second is not None else None):
            if deposit is not None and deposit not in self.corrected:
                self.corrected.add(deposit)
                deposit.place += self.inward
                deposit.above += self.inward
                deposit.retreat += self.inward
        return action


class ExtendedSecondNine(DiagnosedBoundedFinalGrasp):
    def after_first_column(self, observation, task, current_step):
        ready = self.one is not None and failure(self.one, self.one.second_deposit) is None
        if ready and self.second_nine is None:
            yaw = self.estimator.pose[2]
            stride = SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0.])
            goal = self.goal + 10 * stride
            if 0.370 < goal[1] <= 0.385:
                self.second_nine = ObservedNineTransfer(goal, self.target_pose)
                pick = self.second_nine.pick
                opening = pick.geometry.insert_opening
                pick.geometry = FourthGroupGrasp(pick, "nominal")
                pick.geometry.set_load(9)
                pick.geometry.insert_opening = opening
                self.second_nine.bind_env(self.env)
                self.second_nine.reset(self.context)
                self.final_goal = goal + 5 * stride
                self.second_column_start = current_step
                print(json.dumps({"event": "second_nine_extended_reach", "step": current_step,
                                  "goal_xyz_m": goal.tolist()}), flush=True)
        return super().after_first_column(observation, task, current_step)


class PoseGatedCoveragePolicy(CoveragePolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, FullPlanPolicy):
            return GatedClearancePlacement(
                actor, FourTransferReach(actor, branch.estimator), branch.estimator,
                ROOT / "target-pose-probe-2x10/model.pt", self.target_pose_two_view,
            )
        if isinstance(getattr(branch, "geometry", None), DiagnosedBoundedFinalGrasp):
            branch.geometry = ExtendedSecondNine(actor, branch.estimator, extended_reach=True)
        return branch


def make_policy():
    return PoseGatedCoveragePolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = PoseGatedCoveragePolicy
    evaluate_native.main()
