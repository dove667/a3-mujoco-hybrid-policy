"""Add preset grasp-count conditioning to the existing shared FiLM policy."""

import torch
from torch import nn

from model import A3Policy, Encoder


class SharedPlanPolicy(A3Policy):
    def __init__(self, config, experts=4, top_k=2):
        super().__init__(config, experts, top_k)
        self.grasp_plan_embedding = nn.Embedding(10, config.dim_model)
        nn.init.zeros_(self.grasp_plan_embedding.weight)
        self.first_grasp_counts = None

    def set_first_grasp_counts(self, counts):
        self.first_grasp_counts = counts

    def set_task(self, ids):
        counts = self.first_grasp_counts
        if counts is None or counts.shape != ids.shape:
            raise ValueError("Each task sample needs one first-grasp condition")
        super().set_task(ids)
        plan_condition = self.grasp_plan_embedding(counts)
        condition = self.model.decoder.task + plan_condition * (ids == 1).unsqueeze(1)
        self.model.decoder.task = condition
        if isinstance(self.model.encoder, Encoder):
            self.model.encoder.task = condition

    def load_parent_weights(self, weights):
        result = self.load_state_dict(weights, strict=False)
        if result.missing_keys != ["grasp_plan_embedding.weight"] or result.unexpected_keys:
            raise ValueError(f"Unexpected shared-policy checkpoint change: {result}")
