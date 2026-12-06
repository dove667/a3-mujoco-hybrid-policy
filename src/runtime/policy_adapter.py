"""Load a saved scratch checkpoint through the A3 module:factory interface."""
import os
from pathlib import Path

import numpy as np
import torch

from episode_data import CAM
from train import prepare


class PolicyAdapter:
    action_mode = "joint_position"

    def __init__(self, checkpoint, task, device):
        root = Path(__file__).resolve().parent
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = dict(saved["config"])
        config["processor_source"] = str(root / config["processor_source"])
        self.device = torch.device(device)
        self.model, self.preprocess, self.postprocess = self.prepare_model(config, self.device)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.eval()
        self.task_id = torch.tensor([{"2x5": 0, "2x10": 1}[task]], device=self.device)

    def prepare_model(self, config, device):
        return prepare(config, device)

    def reset(self, context):
        self.model.reset()

    @torch.inference_mode()
    def act(self, observation, task=""):
        batch = {"observation.state": torch.as_tensor(observation["observation.state"]).float()[None]}
        for name in CAM:
            image = np.array(observation[name], copy=True)
            batch[name] = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255
        self.model.set_task(self.task_id)
        action = self.postprocess(self.model.select_action(self.preprocess(batch)))
        result = action.detach().cpu().numpy().reshape(16)
        if not np.isfinite(result).all():
            raise ValueError("Policy produced a non-finite action")
        return result


def make_policy():
    return PolicyAdapter(os.environ["A3_MOE_CHECKPOINT"], os.environ["A3_MOE_TASK"],
                         os.environ.get("A3_MOE_DEVICE", "cuda"))
