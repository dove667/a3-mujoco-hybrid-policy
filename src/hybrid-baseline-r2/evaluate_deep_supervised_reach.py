"""Evaluate supervised deep localization with a bounded final-grasp reach."""

import json

import evaluate_native
from bench_narrow_single_grasp import OPENING
from complementary_batch_controller import HoldCommands
from evaluate_deep_supervised import DeepSupervisedPolicy, SupervisedDeepTransfer
from evaluate_retry_reach_nine_cpu import MeasuredReachGrasp


class BoundedFinalGrasp(SupervisedDeepTransfer):
    def make_final_grasp(self):
        grasp = MeasuredReachGrasp(HoldCommands(self.env), "fast")
        grasp.bind_env(self.env)
        grasp.set_load(1)
        grasp.events = []
        grasp.reset_grasp()
        grasp.insert_opening = OPENING
        try:
            grasp.set_goal(self.final_goal)
        except ValueError:
            grasp.advance("learned", "final_grasp_reach_limit")
        print(json.dumps({"event": "final_grasp_goal", "xyz_m": self.final_goal.tolist(),
                          "max_y_m": grasp.max_goal_y, "accepted": grasp.goal is not None}), flush=True)
        return grasp


class BoundedReachPolicy(DeepSupervisedPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if task == "2x10" and column == 1 and first_grasp == 9:
            branch.geometry = BoundedFinalGrasp(actor, branch.estimator, extended_reach=True)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = BoundedReachPolicy
    evaluate_native.main()
