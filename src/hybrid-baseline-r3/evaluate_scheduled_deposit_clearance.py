"""Test extra wall clearance for the final long scheduled deposit."""

import json

import numpy as np

import evaluate_native
from evaluate_scheduled_deep_load import CountAwareScheduledPolicy, DeepLoadSchedule


class LastBatchClearance(DeepLoadSchedule):
    def reset(self, context):
        super().reset(context)
        self.last_deposit_corrected = False

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if len(self.later) != 3 or self.last_deposit_corrected:
            return action
        last = self.later[-1]
        deposit = last.second_deposit
        column, row, count = last.transfer
        if deposit is not None and column == 1 and row > 0 and count >= 7:
            self.last_deposit_corrected = True
            yaw = float(self.target_pose[2])
            shift = .005 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            deposit.place += shift
            deposit.above += shift
            deposit.retreat += shift
            print(json.dumps({"event": "last_scheduled_deposit_clearance", "step": self.control_step,
                              "transfer": last.transfer, "shift_xyz_m": shift.tolist()}), flush=True)
        return action


class ScheduledClearancePolicy(CountAwareScheduledPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), DeepLoadSchedule):
            branch.geometry = LastBatchClearance(actor, branch.estimator, first_grasp)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = ScheduledClearancePolicy
    evaluate_native.main()
