"""Run the two-column 9+1 plan using reset vision and contact feedback."""

import numpy as np

from complementary_batch_controller import HoldCommands, SOURCE_PITCH_M
from eval_visual_first_deposit_2x10 import VisualPlacementPolicy
from eval_visual_nine_plus_one_2x10 import NinePlusOneGrasp, ObservedNineTransfer, main
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_last_cookie_after_nine import LastCookieController
from probe_nine_plus_one_second_column import DeepSingleCookieGrasp, move_to_other_column


def failure(controller, deposit):
    if controller is None:
        return None
    return controller.failure or (deposit.failure if deposit is not None else None)


class FullNinePlusOneGrasp(NinePlusOneGrasp):
    def reset(self, context):
        super().reset(context)
        self.second_nine = None
        self.second_one = None
        self.second_column_start = None
        self.second_one_start = None
        self.final_goal = None
        self.hold_steps = 0

    def after_first_column(self, observation, task, current_step):
        if self.one is None or failure(self.one, self.one.second_deposit):
            return super().after_first_column(observation, task, current_step)
        if self.second_nine is None:
            yaw = self.estimator.pose[2]
            stride = SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0])
            nine_goal = self.goal + 10 * stride
            self.final_goal = nine_goal + 5 * stride
            self.second_nine = ObservedNineTransfer(nine_goal, self.target_pose)
            self.second_nine.bind_env(self.env)
            self.second_nine.reset(self.context)
            self.second_column_start = current_step
            print(f"Starting second column at step {current_step}", flush=True)

        nine = self.second_nine
        if not nine.finished:
            before = nine.deposit
            previous_limit = MAX_PHASE_STEPS["approach"]
            MAX_PHASE_STEPS["approach"] = 110
            try:
                action = nine.act(observation, task)
            finally:
                MAX_PHASE_STEPS["approach"] = previous_limit
            if before is None and nine.deposit is not None:
                move_to_other_column(nine.deposit, self.env, self.target_pose)
            return action
        if failure(nine, nine.deposit) is not None:
            self.hold_steps += 1
            return self.env.last_applied_action.copy()

        if self.second_one is None:
            self.second_one_start = current_step
            self.second_one = LastCookieController(
                self.env, nine.pick.goal, self.estimator.pose[2], self.target_pose, current_step,
            )
            self.second_one.grasp = self.make_final_grasp()
            print(f"Starting final one-cookie complement at step {current_step}", flush=True)

        one = self.second_one
        if one.finished:
            self.hold_steps += 1
            return self.env.last_applied_action.copy()
        before = one.second_deposit
        action = one.act(observation, task)
        if before is None and one.second_deposit is not None:
            move_to_other_column(one.second_deposit, self.env, self.target_pose)
        return action

    def make_final_grasp(self):
        grasp = DeepSingleCookieGrasp(HoldCommands(self.env), "fast")
        grasp.bind_env(self.env)
        grasp.set_load(1)
        grasp.events = []
        grasp.reset_grasp()
        grasp.set_goal(self.final_goal)
        return grasp

    def second_column_evidence(self):
        nine, one = self.second_nine, self.second_one
        if nine is None:
            return None
        return {
            "start_step": self.second_column_start, "last_grasp_start_step": self.second_one_start,
            "nine_goal": nine.pick.goal.tolist(), "one_goal": self.final_goal.tolist(),
            "third": {"grasp": nine.pick.geometry.events, "handoffs": nine.handoffs,
                      "failure": failure(nine, nine.deposit),
                      "deposited_column": nine.deposit.target_column if nine.deposit else None},
            "fourth": {"grasp": one.grasp.events, "handoff": one.handoff, "transitions": one.transitions,
                       "failure": failure(one, one.second_deposit),
                       "deposited_column": one.second_deposit.target_column if one.second_deposit else None}
            if one is not None else None,
        }


class FullNinePlusOnePolicy(VisualPlacementPolicy):
    @property
    def finished(self):
        return self.geometry.hold_steps >= 25


if __name__ == "__main__":
    main(FullNinePlusOneGrasp, FullNinePlusOnePolicy)
