"""Add an explicit 2×10 grasp-plan condition to the existing decoder FiLM."""

import os
import re
from pathlib import Path

import torch
from prefix_policy import PrefixPolicy
from torch import nn

FIRST_GRASP = re.compile(r"\bGrasp ([1-9]) cookies first, then ([1-9])\b", re.IGNORECASE)
SKIP_GRASP = "Skip grasp 1 and transfer 10 cookies with grasp 2"


def first_grasp_from_instruction(instruction):
    if SKIP_GRASP.lower() in instruction.lower():
        return 0
    match = FIRST_GRASP.search(instruction)
    if match is not None:
        first, second = map(int, match.groups())
        if first + second == 10:
            return first
    raise ValueError(f"Expected an explicit 2×10 grasp plan: {instruction!r}")


class GraspPlanFiLM(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, dimension))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.counts = None

    def condition_decoder(self, decoder, _args):
        if self.counts is None or len(self.counts) != len(decoder.task):
            raise ValueError("Each decoder example needs a grasp-plan condition")
        counts = self.counts.to(dtype=decoder.task.dtype)
        features = torch.stack(((counts - 5) / 5, (counts == 0).to(counts.dtype)), dim=1)
        decoder.task = decoder.task + self.residual(features)


class PlanPolicy(PrefixPolicy):
    def __init__(self, checkpoint, prefix, seed, adapter):
        super().__init__(checkpoint, "2x10", prefix, seed)
        saved = torch.load(adapter, map_location="cpu", weights_only=True)
        if Path(saved["parent"]).resolve() != Path(checkpoint).resolve():
            raise ValueError("The grasp-plan FiLM adapter belongs to a different parent checkpoint")
        self.plan = GraspPlanFiLM(self.model.config.dim_model).to(self.device).eval()
        self.plan.load_state_dict(saved["adapter"], strict=True)
        self.use_instruction = saved["use_instruction"]
        self.model.model.decoder.register_forward_pre_hook(self.plan.condition_decoder)

    def reset(self, context):
        super().reset(context)
        count = first_grasp_from_instruction(context.task)
        self.plan.counts = torch.tensor([count if self.use_instruction else 5], device=self.device)
        print(f"Grasp-plan first count {count}, condition={self.use_instruction}", flush=True)


def make_policy():
    return PlanPolicy(
        os.environ["A3_MOE_CHECKPOINT"], int(os.environ["A3_MOE_PREFIX"]),
        int(os.environ["A3_MOE_SEED"]), os.environ["A3_MOE_PLAN_WEIGHTS"],
    )
