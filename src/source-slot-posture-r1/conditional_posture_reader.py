"""Read conditional upright scores from public RGB without offline labels."""

import numpy as np
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from grid_runtime import SourceGridReader
from slot_presence_model import make_model
from source_slot_patches import SourceSlotSampler

ARCHITECTURE = "shared_front_slot_patch_conditional_upright_v1"


class ConditionalPostureReader:
    def __init__(self, checkpoint, grid_checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["architecture"] != ARCHITECTURE:
            raise ValueError("Unsupported conditional source posture model")
        with torch.random.fork_rng(devices=[]):
            self.model = make_model().eval()
        self.model.load_state_dict(saved["weights"], strict=True)
        self.grid = SourceGridReader(grid_checkpoint)
        self.sampler = SourceSlotSampler(
            load_config(resource_root() / "configs/cookie_batch.yaml")
        )

    @torch.inference_mode()
    def read(self, observation):
        endpoints = self.grid.read(observation)
        patches, validity, _ = self.sampler.sample(
            observation["observation.images.front"], endpoints
        )
        tensor = (
            torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
        )
        scores = self.model(tensor).sigmoid().numpy()
        if scores.shape != (80,) or not np.isfinite(scores).all():
            raise ValueError("Invalid conditional posture scores")
        scores[validity < 0.95] = 0.5
        self.last_endpoints = endpoints.copy()
        self.last_valid_fraction = validity.copy()
        return scores
