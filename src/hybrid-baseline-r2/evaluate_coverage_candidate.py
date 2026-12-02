"""Evaluate one instruction-driven policy with the current 2×5 and 2×10 controllers."""

import json
import os

import numpy as np

import evaluate_native
from complementary_batch_controller import HoldCommands, SOURCE_PITCH_M
from eval_visual_four_deposits_2x10 import FourTransferGrasp, FullPlanPolicy, placed
from evaluate_column_deposit import ColumnDepositPolicy
from evaluate_deep_supervised_reach import BoundedFinalGrasp, BoundedReachPolicy
from evaluate_four_transfer_clearance import ClearancePlacementPolicy
from instruction_policy import ROOT
from probe_fourth_batch_2x10 import DeepSourceGrasp, FourthBatchController
from probe_third_batch_2x10 import ThirdBatchController


class FourthGroupGrasp(DeepSourceGrasp):
    def set_goal(self, xyz):
        # The original depth window excluded the fourth group under box translation.
        goal = np.asarray(xyz, dtype=np.float64)
        if (goal.shape != (3,) or not np.isfinite(goal).all()
                or not 0.055 <= goal[0] <= 0.140 or not 0.350 <= goal[1] <= 0.415
                or not 0.755 <= goal[2] <= 0.790):
            raise ValueError("Fourth group is outside the configured approach envelope")
        self.goal = goal
        self.advance("high_approach")


class ReachableFourthBatch(FourthBatchController):
    def __init__(self, env, first_goal, yaw, target_pose, start):
        ThirdBatchController.__init__(self, env, first_goal, yaw, target_pose, start)
        self.second_goal += 5 * SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0])
        self.grasp = FourthGroupGrasp(HoldCommands(env), "fast")
        self.grasp.bind_env(env)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_goal(self.second_goal)


class FourTransferReach(FourTransferGrasp):
    def act(self, observation, task=""):
        if len(self.later) == 1 and placed(self.later[0]) and self.plan_failure is None:
            goal = self.source_estimator.first_group(5)
            try:
                final = ReachableFourthBatch(
                    self.env, goal["goal_xyz_m"], goal["source_pose_xy_yaw"][2],
                    self.target_pose, self.control_step,
                )
            except ValueError as error:
                self.plan_failure = str(error)
                print(json.dumps({"event": "fourth_group_rejected", "step": self.control_step,
                                  "failure": self.plan_failure}), flush=True)
            else:
                self.later.append(final)
                print(json.dumps({"event": "fourth_group_accepted", "step": self.control_step,
                                  "goal_xyz_m": final.second_goal.tolist()}), flush=True)
        return super().act(observation, task)


class DiagnosedBoundedFinalGrasp(BoundedFinalGrasp):
    def reset(self, context):
        super().reset(context)
        self.reported_second_nine = False

    def after_first_column(self, observation, task, current_step):
        action = super().after_first_column(observation, task, current_step)
        if self.second_nine is not None and self.second_nine.finished and not self.reported_second_nine:
            self.reported_second_nine = True
            evidence = self.second_column_evidence()["third"]
            print(json.dumps({"event": "second_nine_outcome", "step": current_step, **evidence}), flush=True)
        return action


class CoveragePolicy(ColumnDepositPolicy, BoundedReachPolicy):
    def __init__(self, checkpoint, device, **paths):
        if paths.get("source_pose_2x5") is None:
            paths["source_pose_2x5"] = ROOT / "source-pose-supervised-reset-2x5/model.pt"
        super().__init__(checkpoint, device, **paths)

    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, FullPlanPolicy):
            return ClearancePlacementPolicy(
                actor, FourTransferReach(actor, branch.estimator), branch.estimator,
                ROOT / "target-pose-probe-2x10/model.pt", second_row_shift=0.,
            )
        if isinstance(getattr(branch, "geometry", None), BoundedFinalGrasp):
            branch.geometry = DiagnosedBoundedFinalGrasp(actor, branch.estimator, extended_reach=True)
        return branch


def make_policy():
    return CoveragePolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = CoveragePolicy
    evaluate_native.main()
