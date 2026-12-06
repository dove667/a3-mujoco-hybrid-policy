"""Run the frozen A3 MoE-ACT policy with a specified action execution prefix."""
import os

import torch

from policy_adapter import PolicyAdapter


class PrefixPolicy(PolicyAdapter):
    def __init__(self, checkpoint, task, prefix, seed, *, device="cuda"):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        super().__init__(checkpoint, task, device)
        if self.model.config.temporal_ensemble_coeff is not None:
            raise ValueError("The prefix comparison requires the standard ACT action queue")
        if not 1 <= prefix <= self.model.config.chunk_size:
            raise ValueError(f"Execution prefix must fit the action chunk: {prefix}")
        self.model.config.n_action_steps = prefix
        self.prefix = prefix
        self.seed = seed

    def reset(self, context):
        if context.seed != self.seed:
            raise ValueError(f"Expected simulator seed {self.seed}, got {context.seed}")
        torch.manual_seed(self.seed)
        super().reset(context)
        self.step = 0
        print(f"Policy reset: seed={self.seed} chunk={self.model.config.chunk_size} prefix={self.prefix}")

    def act(self, observation, task=""):
        queue = self.model._action_queue
        expected = (-self.step) % self.prefix
        if queue.maxlen != self.prefix or len(queue) != expected:
            raise RuntimeError(f"Unexpected action queue before step {self.step}: {len(queue)}")
        action = super().act(observation, task)
        if len(queue) != (expected - 1) % self.prefix:
            raise RuntimeError(f"Unexpected action queue after step {self.step}: {len(queue)}")
        self.step += 1
        return action


def make_policy():
    return PrefixPolicy(
        os.environ["A3_MOE_CHECKPOINT"],
        os.environ["A3_MOE_TASK"],
        int(os.environ["A3_MOE_PREFIX"]),
        int(os.environ["A3_MOE_SEED"]),
    )
