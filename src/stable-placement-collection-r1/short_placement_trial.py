"""Run a public-policy placement prefix followed by a fixed public-state retreat."""

import numpy as np
from public_controller_readout import policy_controller


class ShortPlacementTrial:
    """A bounded learning trial, separate from full native benchmark evaluation."""

    def __init__(
        self,
        inner,
        *,
        selected_batch,
        policy_limit=1200,
        settle_steps=240,
        controller=policy_controller,
    ):
        if (
            type(selected_batch) is not int
            or selected_batch not in range(4)
            or type(policy_limit) is not int
            or policy_limit <= 0
            or type(settle_steps) is not int
            or settle_steps < 240
        ):
            raise ValueError("Invalid public learning-trial budget or operation")
        self.inner = inner
        self.selected_batch = selected_batch
        self.policy_limit = policy_limit
        self.settle_steps = settle_steps
        self.controller = controller

    @property
    def action_mode(self):
        return self.inner.action_mode

    def reset(self, context):
        self.inner.reset(context)
        self.policy_steps = 0
        self.tail_steps = 0
        self.decision = None
        self.public_height_goal = None
        self.last_policy_action = None
        self.stop_reason = None
        self.finished = False

    def act(self, observation, task=""):
        if self.finished:
            raise RuntimeError("Learning trial is already complete")
        if self.public_height_goal is None:
            control = self.controller(self.inner) if self.policy_steps else None
            completed = (
                self.decision is not None
                and control is not None
                and control.batch_index > self.selected_batch
            )
            recovering = (
                self.decision is not None
                and control is not None
                and control.stage.startswith(("RECOVER", "REPAIR"))
            )
            exhausted = self.policy_steps >= self.policy_limit
            if completed or exhausted or recovering:
                if completed:
                    self.stop_reason = "public_batch_completed"
                elif recovering:
                    self.stop_reason = "public_placement_recovery"
                else:
                    self.stop_reason = "policy_budget_exhausted"
                self.public_height_goal = (
                    float(observation["observation.eef_pose"][2]) + 0.12
                )
            else:
                action = self.inner.act(observation, task)
                self.policy_steps += 1
                self.last_policy_action = np.asarray(action, dtype=float).copy()
                hook = getattr(self.inner, "late_placement_offset", None)
                if hook is not None and self.selected_batch in hook.decisions:
                    self.decision = dict(hook.decisions[self.selected_batch])
                return action
        action = np.zeros(14)
        action[6] = self.last_policy_action[6]
        action[13] = self.last_policy_action[13]
        if (
            self.tail_steps < 180
            and float(observation["observation.eef_pose"][2])
            < self.public_height_goal - 0.002
        ):
            action[2] = 0.2
        self.tail_steps += 1
        self.finished = self.tail_steps == self.settle_steps
        return action
