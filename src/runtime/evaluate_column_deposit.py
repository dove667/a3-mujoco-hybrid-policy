"""Test visual two-column placement through the public A3 observation interface."""

import os
from pathlib import Path

import evaluate_native
from eval_fast_two_view_deposit_2x5 import RefinedLateralPosePolicy, TwoColumnGrasp
from instruction_policy import ROOT, SOURCE
from observation_policy import ObservationPolicy
from visual_regrasp_goal import VisualRegraspGoal


class ColumnDepositPolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        if task != "2x5" or column != 1:
            return super().build_policy(actor, task, column, first_grasp)

        occupancy = SOURCE / "source-occupancy-seed-isolated-weights/current-lr-1e-03-step-0900.pt"
        estimator = VisualRegraspGoal(occupancy, self.source_pose_2x5, actor.device)
        geometry = TwoColumnGrasp(actor, estimator)
        lateral = Path(os.environ["A3_COLUMN_DEPOSIT_LATERAL_WEIGHTS"])
        policy = RefinedLateralPosePolicy(
            actor, geometry, estimator, ROOT / "target-pose-probe/model.pt", lateral,
        )
        policy.task_name = "2x5"
        return policy
