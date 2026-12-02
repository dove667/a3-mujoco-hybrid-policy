"""Evaluate inward target clearance for the first two five-cookie placements."""

import json
import os

import numpy as np

import evaluate_native
from eval_visual_four_deposits_2x10 import FullPlanPolicy
from evaluate_four_transfer_target import FourTransferTargetPolicy
from instruction_policy import ROOT
from observation_policy import ObservationPolicy

INWARD_SHIFT_M = -0.005


class ClearancePlacementPolicy(FourTransferTargetPolicy):
    def __init__(self, actor, geometry, estimator, target_head, second_row_shift):
        super().__init__(actor, geometry, estimator, target_head, None)
        self.second_row_shift = second_row_shift

    def reset(self, context):
        super().reset(context)
        self.corrected = set()

    def act(self, observation, task=""):
        action = super().act(observation, task)
        geometry = self.geometry
        second = geometry.second.second_deposit if geometry.second is not None else None
        for batch, deposit in enumerate((geometry.placement, second), start=1):
            if deposit is None or deposit in self.corrected:
                continue
            self.corrected.add(deposit)
            yaw = geometry.target_pose[2]
            cos, sin = np.cos(yaw), np.sin(yaw)
            dx, dy = INWARD_SHIFT_M, self.second_row_shift if batch == 2 else 0.
            shift = np.array([cos * dx - sin * dy, sin * dx + cos * dy, 0.])
            deposit.place += shift
            deposit.above += shift
            deposit.retreat += shift
            print(json.dumps({"event": "placement_clearance", "batch": batch, "step": self.control_step,
                              "shift_world_xyz_m": shift.tolist()}), flush=True)
        return action


class ClearanceObservationPolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, FullPlanPolicy):
            second_row_shift = float(os.environ.get("A3_SECOND_ROW_SHIFT_M", "0"))
            return ClearancePlacementPolicy(
                actor, branch.geometry, branch.estimator, ROOT / "target-pose-probe-2x10/model.pt", second_row_shift,
            )
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = ClearanceObservationPolicy
    evaluate_native.main()
