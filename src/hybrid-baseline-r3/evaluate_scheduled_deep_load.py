"""Use count-aware closure for deeper transfers in the variable-count schedule."""

import json

import numpy as np

import evaluate_native
from complementary_batch_controller import ComplementaryBatchController, HoldCommands, SOURCE_PITCH_M
from eval_visual_four_deposits_2x10 import placed
from evaluate_coverage_candidate import FourthGroupGrasp
from evaluate_scheduled_first_tracking import GuidedFirstGroup, GuidedScheduledPolicy
from scheduled_transfer_2x10 import ScheduledBatch


class CountAwareDeepBatch(ScheduledBatch):
    def __init__(self, env, estimate, target, step, transfer):
        column, row_start, count = transfer
        origin = np.asarray(estimate["goal_xyz_m"])
        yaw = estimate["source_pose_xy_yaw"][2]
        stride = SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        ComplementaryBatchController.__init__(self, env, origin, yaw, target, step)
        self.transfer = transfer
        self.second_goal = origin + (10 * column + row_start + (count - 5) / 2) * stride
        self.grasp = FourthGroupGrasp(HoldCommands(env), "fast")
        self.grasp.bind_env(env)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_load(count)
        self.grasp.set_goal(self.second_goal)


class DeepLoadSchedule(GuidedFirstGroup):
    def reset(self, context):
        super().reset(context)
        self.history = set()

    def act(self, observation, task=""):
        active = self.later[-1] if self.later else None
        if active is not None and active.finished and active not in self.history:
            self.history.add(active)
            print(json.dumps({"event": "scheduled_group_outcome", "step": self.control_step,
                              "transfer": active.transfer, "grasp": active.grasp.events,
                              "handoff": active.handoff, "failure": active.failure,
                              "placement_failure": active.second_deposit.failure if active.second_deposit else None}),
                  flush=True)

        first_done = self.placement is not None and self.placement.finished and self.placement.failure is None
        if first_done and (active is None or placed(active)) and len(self.later) < 3 and self.failure is None:
            column, row_start, count = transfer = self.schedule[len(self.later) + 1]
            estimate = self.estimator.first_group(5)
            depth = (estimate["goal_xyz_m"][1] + (10 * column + row_start + (count - 5) / 2)
                     * SOURCE_PITCH_M * np.cos(estimate["source_pose_xy_yaw"][2]))
            if depth > .370 and count > 1:
                try:
                    active = CountAwareDeepBatch(self.env, estimate, self.target_pose, self.control_step, transfer)
                except ValueError as error:
                    self.failure = str(error)
                else:
                    self.later.append(active)
                    print(json.dumps({"event": "scheduled_deep_load", "step": self.control_step,
                                      "transfer": transfer, "goal_xyz_m": active.second_goal.tolist(),
                                      "secure_opening": active.grasp.secure_opening}), flush=True)
        return super().act(observation, task)


class CountAwareScheduledPolicy(GuidedScheduledPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), GuidedFirstGroup):
            branch.geometry = DeepLoadSchedule(actor, branch.estimator, first_grasp)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = CountAwareScheduledPolicy
    evaluate_native.main()
