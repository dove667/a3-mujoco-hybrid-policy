"""Apply a fixed whole-episode horizon after small-controller initialization."""

import json


def wrap_start_transfer(original, horizon):
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Require a positive integer planning horizon")

    def start_transfer(self):
        original(self)
        controller = self.transfer.controller
        previous = controller.max_steps
        # The enclosing act appends its current observation action after startup.
        prefix_actions = len(self.trace) + 1
        controller.set_budget(max(1, horizon - prefix_actions))
        self.policy_horizon_event = {
            "event": "apply_effective_planning_horizon",
            "whole_policy_horizon": horizon,
            "source_observation_actions": prefix_actions,
            "previous_controller_horizon": previous,
            "effective_controller_horizon": controller.max_steps,
            "input_contract": "One fixed policy hyperparameter and own public action clock",
        }
        print(json.dumps(self.policy_horizon_event), flush=True)

    start_transfer._effective_horizon = horizon
    return start_transfer
