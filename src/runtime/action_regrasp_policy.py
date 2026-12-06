"""Apply a seed-held-out action FiLM to the initial natural-source control window."""

from pathlib import Path

import torch

from train_action_regrasp import ACTIVE_STEPS, PREFIX, ActionRegraspFiLM
from train_regrasp_film import feature_tensor
from train_retreat_film import make_features


class ActionRegraspPolicy:
    def __init__(self, actor, path, parent, task_id, seed):
        self.actor = actor
        self.task_id = task_id
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (Path(checkpoint["parent"]).resolve() != Path(parent).resolve()
                or checkpoint["phase"] != "action_regrasp" or checkpoint["heldout"][task_id] != seed):
            raise ValueError("Expected a held-out action FiLM for the task and seed")
        if actor.prefix != PREFIX or ACTIVE_STEPS % PREFIX:
            raise ValueError("The adapter requires the trained eight-step action prefix")
        self.conditioning = checkpoint.get("conditioning")
        self.feature_count = checkpoint.get("feature_count", 8)
        self.goal_xyz = None
        self.adapter = ActionRegraspFiLM(self.feature_count).to(actor.device).eval()
        self.adapter.load_state_dict(checkpoint["adapter"], strict=True)

    def reset(self, context):
        self.actor.reset(context)

    def set_goal(self, xyz):
        self.goal_xyz = xyz

    @torch.inference_mode()
    def act(self, observation, task=""):
        step = self.actor.step
        unavailable_goal = self.conditioning == "goal" and self.goal_xyz is None
        if step >= ACTIVE_STEPS or step % PREFIX or unavailable_goal:
            return self.actor.act(observation, task)
        device = self.actor.device
        sensed = torch.tensor([make_features(observation)], dtype=torch.float32, device=device)
        task_ids = torch.tensor([self.task_id], device=device)
        elapsed = torch.tensor([step / ACTIVE_STEPS], dtype=torch.float32, device=device)
        features = feature_tensor(sensed, task_ids, elapsed)
        if self.feature_count == 11:
            goal_delta = features.new_zeros((1, 3))
            if self.conditioning == "goal":
                from train_goal_regrasp import GOAL_SCALE

                current = features.new_tensor(observation["observation.eef_pose"][:3])
                goal = features.new_tensor(self.goal_xyz)
                goal_delta = ((goal - current) / features.new_tensor(GOAL_SCALE)).clamp(-3, 3)[None]
            features = torch.cat((features, goal_delta), dim=1)

        def apply(_module, _arguments, output):
            actions, latent = output
            prefix = self.adapter(actions[:, :PREFIX], features)
            return torch.cat((prefix, actions[:, PREFIX:]), dim=1), latent

        hook = self.actor.model.model.register_forward_hook(apply)
        try:
            return self.actor.act(observation, task)
        finally:
            hook.remove()
