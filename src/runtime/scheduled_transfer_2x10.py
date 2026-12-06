"""Generalize the visual 2×10 transfer controller to a requested count and complement."""

import numpy as np

from bench_narrow_single_grasp import ExtendedLastCookieGrasp
from complementary_batch_controller import ComplementaryBatchController, HoldCommands, SOURCE_PITCH_M
from eval_visual_first_deposit_2x10 import PlacementAwareGrasp
from eval_visual_four_deposits_2x10 import placed
from geometry_deposit_2x10 import FirstDepositServo


def transfer_schedule(first):
    if not 2 <= first <= 8:
        raise ValueError("The scheduled controller accepts first grasps from two through eight")
    return [(0, 0, first), (0, first, 10 - first), (1, 0, first), (1, first, 10 - first)]


class ScheduledDeposit(FirstDepositServo):
    def __init__(self, env, target_pose, observation, count, row_start, use_other_column):
        super().__init__(env, target_pose, count, observation)
        table = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        columns = np.unique(table[:, 0])
        prior = self.target_column
        destination = 1 - prior if use_other_column else prior
        rows = np.sort(table[np.isclose(table[:, 0], columns[destination]), 1])
        bias = (0.005, 0.003)
        dx = columns[destination] + bias[destination] - columns[prior] - bias[prior]
        dy = rows[row_start:row_start + count].mean() - rows[:count].mean()
        if row_start:
            dy += 0.008
        yaw = target_pose[2]
        shift = np.array([dx * np.cos(yaw) - dy * np.sin(yaw), dx * np.sin(yaw) + dy * np.cos(yaw), 0])
        self.place += shift
        self.above += shift
        self.retreat += shift
        self.target_column = destination


class ScheduledBatch(ComplementaryBatchController):
    def __init__(self, env, estimate, target, step, transfer):
        column, row_start, count = transfer
        origin = np.asarray(estimate["goal_xyz_m"])
        yaw = estimate["source_pose_xy_yaw"][2]
        stride = SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0])
        super().__init__(env, origin, yaw, target, step)
        self.transfer = transfer
        self.second_goal = origin + (10 * column + row_start + (count - 5) / 2) * stride
        if self.second_goal[1] > 0.37:
            self.grasp = ExtendedLastCookieGrasp(HoldCommands(env), "fast")
            self.grasp.bind_env(env)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_load(count)
        self.grasp.set_goal(self.second_goal)

    def carry(self, observation):
        command = super().carry(observation)
        if self.second_deposit is not None:
            column, row_start, count = self.transfer
            self.second_deposit = ScheduledDeposit(
                self.env, self.target_pose, observation, count, row_start, bool(column),
            )
        return command


class ScheduledTransferGrasp(PlacementAwareGrasp):
    def __init__(self, actor, estimator, first):
        super().__init__(actor, enable_placement=True)
        self.estimator = estimator
        self.schedule = transfer_schedule(first)

    def reset(self, context):
        super().reset(context)
        self.later = []
        self.failure = None
        self.hold_steps = 0

    def act(self, observation, task=""):
        active = self.later[-1] if self.later else None
        first_done = self.placement is not None and self.placement.finished and self.placement.failure is None
        if first_done and (active is None or placed(active)) and len(self.later) < 3 and self.failure is None:
            try:
                active = ScheduledBatch(
                    self.env, self.estimator.first_group(5), self.target_pose,
                    self.control_step, self.schedule[len(self.later) + 1],
                )
            except ValueError as error:
                self.failure = str(error)
            else:
                self.later.append(active)
        if active is not None and not active.finished:
            self.control_step += 1
            return active.act(observation, task)
        if len(self.later) == 3 and placed(active):
            self.control_step += 1
            self.hold_steps += 1
            return self.env.last_applied_action.copy()
        return super().act(observation, task)

    def later_evidence(self):
        return [{
            "plan": controller.transfer, "source_goal": controller.second_goal.tolist(),
            "events": controller.grasp.events, "transitions": controller.transitions,
            "failure": controller.failure,
            "deposit_failure": controller.second_deposit.failure if controller.second_deposit else None,
        } for controller in self.later]
