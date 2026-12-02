"""Keep a verified five-cookie pinch through the first lift and carrying phase."""

import json

from complementary_batch_controller import ComplementaryBatchController
from evaluate_coverage_candidate import FourTransferReach
from evaluate_coverage_pose_gate import GatedClearancePlacement
import evaluate_unified_candidate as unified
from geometry_deposit_2x10 import FirstDepositServo


class FirstFiveCarry(ComplementaryBatchController):
    def carry(self, observation):
        command = super().carry(observation)
        if self.second_deposit is not None:
            self.second_deposit = FirstDepositServo(self.env, self.target_pose, 5, observation)
        return command


class HoldFirstFive(FourTransferReach):
    def reset(self, context):
        super().reset(context)
        self.first_carry = None

    def act(self, observation, task=""):
        if self.placement is not None or self.phase != "learned" or not self.events:
            return super().act(observation, task)
        if self.events[-1]["reason"] != "bilateral_contact_in_secure_jaw_range":
            return super().act(observation, task)
        if self.first_carry is None:
            estimate = self.source_estimator.first_group(5)
            self.first_carry = FirstFiveCarry(
                self.env, self.goal, estimate["source_pose_xy_yaw"][2], self.target_pose, self.control_step,
            )
            grasp = self.first_carry.grasp
            grasp.jaw_command = self.jaw_command
            grasp.advance("learned", self.events[-1]["reason"])
            print(json.dumps({"event": "hold_first_five", "step": self.control_step,
                              "jaw_command": grasp.jaw_command, "tracker": grasp.variant}), flush=True)
        carry = self.first_carry
        if carry.failure is not None:
            return super().act(observation, task)
        command = carry.act(observation, task)
        self.control_step += 1
        if carry.second_deposit is not None:
            self.placement = carry.second_deposit
            self.placement_step = self.control_step
            print(json.dumps({"event": "first_five_carry_complete", "step": self.control_step,
                              "lift": carry.handoff}), flush=True)
        elif carry.failure is not None:
            print(json.dumps({"event": "first_five_carry_failed", "step": self.control_step,
                              "reason": carry.failure,
                              "lift_steps": carry.lift_steps,
                              "wrist_xyz_m": observation["observation.eef_pose"][:3].tolist(),
                              "force_n": observation["observation.force"][12:14].tolist()}), flush=True)
        return command


class HoldPinchPolicy(unified.UnifiedPublicPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if task == "2x10" and isinstance(branch, GatedClearancePlacement):
            branch.geometry = HoldFirstFive(actor, branch.estimator)
        return branch


if __name__ == "__main__":
    unified.UnifiedPublicPolicy = HoldPinchPolicy
    unified.main()
