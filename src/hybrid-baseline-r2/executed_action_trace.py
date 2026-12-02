"""Persist the final outer-policy action and its public input for exact replay."""

import json

import numpy as np
from public_controller_readout import policy_controller


class ExecutedActionTraceMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed_actions = []

    def reset(self, context):
        super().reset(context)
        self.executed_actions = []

    def act(self, observation, task=""):
        action = super().act(observation, task)
        control = policy_controller(self)
        row = {"action": np.asarray(action).tolist(),
            "action_source": "returned_by_outer_policy",
            "executed_phase": getattr(control, "stage", None),
            "eef_pose_public": np.asarray(observation["observation.eef_pose"]).tolist(),
            "force_public": np.asarray(observation["observation.force"]).tolist()}
        self.executed_actions.append(row)
        with (self.frames / "executed-actions.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return action

    @property
    def trace(self):
        trace = super().trace
        assert sum("action" in row for row in trace) == len(self.executed_actions)
        actions = iter(self.executed_actions)
        return [{**row, "inner_suggested_action": row["action"], **next(actions)}
                if "action" in row else row for row in trace]
