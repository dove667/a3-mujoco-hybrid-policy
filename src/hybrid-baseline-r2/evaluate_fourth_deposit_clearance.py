"""Validate a smaller inward offset on the final long deposit in closed loop."""

import json

import numpy as np

import evaluate_integrated as evaluation
from evaluate_candidate_v4 import CandidateV4
from evaluate_unified_candidate import HighApproachSchedule


class FourthDepositClearance(CandidateV4):
    def __init__(self, checkpoint, _device):
        super().__init__(checkpoint, "cpu")

    def reset(self, context):
        super().reset(context)
        self.corrected_final_deposit = False

    def act(self, observation, task=""):
        action = super().act(observation, task)
        geometry = getattr(self.policy, "geometry", None)
        if (
            isinstance(geometry, HighApproachSchedule)
            and geometry.last_deposit_corrected
            and not self.corrected_final_deposit
        ):
            self.corrected_final_deposit = True
            last = geometry.later[-1]
            yaw = float(geometry.target_pose[2])
            outward = -0.004 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            deposit = last.second_deposit
            deposit.place += outward
            deposit.above += outward
            deposit.retreat += outward
            print(json.dumps({
                "event": "fourth_deposit_clearance", "step": geometry.control_step,
                "requested_transfer": last.transfer, "correction_xyz_m": outward.tolist(),
            }), flush=True)
        return action


if __name__ == "__main__":
    evaluation.IntegratedPolicy = FourthDepositClearance
    evaluation.main()
