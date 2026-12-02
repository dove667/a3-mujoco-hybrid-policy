"""Test a small inset from each target wall after bounded source fusion."""

import json

import numpy as np

import evaluate_integrated as evaluation
from eval_fast_two_view_deposit_2x5 import TwoColumnGrasp
from evaluate_bounded_source_fusion import FusionPolicy


class InwardDepositPolicy(FusionPolicy):
    def reset(self, context):
        super().reset(context)
        self.adjusted_deposits = set()

    def act(self, observation, task=""):
        action = super().act(observation, task)
        geometry = getattr(self.policy, "geometry", None)
        if isinstance(geometry, TwoColumnGrasp):
            self.adjust_deposit(geometry, geometry.placement)
            if geometry.second is not None:
                self.adjust_deposit(geometry, geometry.second.second_deposit)
        return action

    def adjust_deposit(self, geometry, deposit):
        if deposit is None or deposit in self.adjusted_deposits:
            return
        yaw = float(geometry.target_pose[2])
        inset_m = 0.004 if deposit.target_column == 0 else -0.004
        shift = inset_m * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        deposit.place += shift
        deposit.above += shift
        deposit.retreat += shift
        self.adjusted_deposits.add(deposit)
        print(json.dumps({
            "event": "two5_inward_deposit", "step": geometry.control_step,
            "target_column": deposit.target_column, "shift_xyz_m": shift.tolist(),
        }), flush=True)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = InwardDepositPolicy
    evaluation.main()
