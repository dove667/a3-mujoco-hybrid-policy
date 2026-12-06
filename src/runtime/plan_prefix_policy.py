"""Evaluate the jointly trained shared FiLM with real or fixed-count input."""

import os

import torch

from plan_adapter import first_grasp_from_instruction
from plan_policy_setup import prepare_plan_policy
from prefix_policy import PrefixPolicy


class PlanPrefixPolicy(PrefixPolicy):
    def __init__(self, checkpoint, task, prefix, seed, force_five, *, device="cuda"):
        super().__init__(checkpoint, task, prefix, seed, device=device)
        self.task_name = task
        self.force_five = force_five

    def prepare_model(self, config, device):
        return prepare_plan_policy(config, device)

    def reset(self, context):
        super().reset(context)
        actual = first_grasp_from_instruction(context.task) if self.task_name == "2x10" else 5
        supplied = 5 if self.force_five else actual
        self.model.set_first_grasp_counts(torch.tensor([supplied], dtype=torch.long, device=self.device))
        print(f"Grasp-plan input: requested {actual}, supplied {supplied}", flush=True)


def make_policy():
    return PlanPrefixPolicy(
        os.environ["A3_MOE_CHECKPOINT"], os.environ["A3_MOE_TASK"], int(os.environ["A3_MOE_PREFIX"]),
        int(os.environ["A3_MOE_SEED"]), os.environ["A3_FORCE_FIVE"] == "1",
        device=os.environ.get("A3_MOE_DEVICE", "cuda"),
    )
