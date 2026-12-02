"""Keep control of the gripper from first contact through scheduled placement."""

import json

import evaluate_native
from evaluate_scheduled_source_vision import ScheduledSourcePolicy
from scheduled_transfer_2x10 import ScheduledBatch, ScheduledTransferGrasp


class GuidedFirstGroup(ScheduledTransferGrasp):
    def reset(self, context):
        super().reset(context)
        self.first_transfer = None

    def act(self, observation, task=""):
        if self.first_transfer is None and self.phase == "approach":
            self.first_transfer = ScheduledBatch(
                self.env, self.estimator.first_group(5), self.target_pose, self.control_step, self.schedule[0],
            )
            self.first_transfer.grasp.variant = self.variant
            self.events = self.first_transfer.grasp.events
        first = self.first_transfer
        if first is None:
            return super().act(observation, task)
        if not first.finished:
            if first.grasp.phase == "learned" and first.grasp.variant != "fast":
                first.grasp.variant = "fast"
                first.grasp.commanded_xyz = None
                print(json.dumps({"event": "first_lift_tracking", "step": self.control_step}), flush=True)
            self.control_step += 1
            return first.act(observation, task)
        if self.phase != "learned":
            self.phase = "learned"
            self.placement = first.second_deposit
            print(json.dumps({"event": "first_group_result", "step": self.control_step,
                              "grasp": first.grasp.events, "lift_handoff": first.handoff,
                              "transitions": first.transitions, "failure": first.failure,
                              "placement_failure": self.placement.failure if self.placement else None}), flush=True)
        return super().act(observation, task)


class GuidedScheduledPolicy(ScheduledSourcePolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), ScheduledTransferGrasp):
            branch.geometry = GuidedFirstGroup(actor, branch.estimator, first_grasp)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = GuidedScheduledPolicy
    evaluate_native.main()
