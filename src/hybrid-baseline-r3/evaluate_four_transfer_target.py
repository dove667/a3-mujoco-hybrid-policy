"""Compare front-only and two-view target localization for the four-transfer plan."""

import json
import os

import torch

import evaluate_native
from eval_shared_hybrid_2x10 import TwoViewTargetPolicy
from eval_visual_four_deposits_2x10 import FullPlanPolicy
from fit_two_view_target_2x10 import TwoViewTargetPose
from instruction_policy import ROOT
from observation_policy import ObservationPolicy


class FourTransferTargetPolicy(FullPlanPolicy):
    def __init__(self, actor, geometry, estimator, target_head, two_view_weights):
        super().__init__(actor, geometry, estimator, target_head)
        self.two_view = None
        self.oracle_yaw = False
        if two_view_weights is not None:
            self.two_view = TwoViewTargetPose().eval()
            weights = torch.load(two_view_weights, map_location="cpu", weights_only=True)
            self.two_view.load_state_dict(weights)

    def reset(self, context):
        super().reset(context)
        self.reported = set()

    def act(self, observation, task=""):
        if self.control_step == 0 and self.two_view is not None:
            # Reuse the first-frame pose estimation used by the 9+1 branch.
            action = TwoViewTargetPolicy.act(self, observation, task)
        else:
            action = super().act(observation, task)
        if self.control_step == 1:
            print(json.dumps({"target_pose_xy_yaw": self.geometry.target_pose.tolist()}), flush=True)
        first = self.geometry.placement
        if first is not None and first.finished and 1 not in self.reported:
            self.reported.add(1)
            print(json.dumps({"transfer": 1, "step": self.control_step, "failure": first.failure,
                              "placement_transitions": first.transitions}), flush=True)
        second = self.geometry.second
        if second is not None and second.finished and 2 not in self.reported:
            self.reported.add(2)
            evidence = self.geometry.second_evidence()
            if second.second_deposit is not None:
                evidence["placement_transitions"] = second.second_deposit.transitions
            print(json.dumps({"transfer": 2, "step": self.control_step, **evidence}), flush=True)
        return action


class FourTransferObservationPolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(branch, FullPlanPolicy):
            weights = self.target_pose_two_view if os.environ.get("A3_FOUR_TARGET_HEAD") == "two-view" else None
            return FourTransferTargetPolicy(
                actor, branch.geometry, branch.estimator, ROOT / "target-pose-probe-2x10/model.pt", weights,
            )
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = FourTransferObservationPolicy
    evaluate_native.main()
