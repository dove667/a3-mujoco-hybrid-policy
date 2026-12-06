"""Infer source presence from public RGB, learned geometry and nominal camera/CAD."""

import numpy as np
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from grid_runtime import SourceGridReader
from slot_presence_model import ARCHITECTURE, make_model
from source_slot_patches import SourceSlotSampler


class SlotPresenceReader:
    def __init__(self, checkpoint, grid_checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["architecture"] != ARCHITECTURE:
            raise ValueError("Unsupported shared source-patch model")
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
        probability = self.model(tensor).sigmoid().numpy()
        if probability.shape != (80,) or not np.isfinite(probability).all():
            raise ValueError("Invalid source patch probabilities")
        # Partial projections provide no confident presence or absence evidence.
        probability[validity < 0.95] = 0.5
        self.last_endpoints = endpoints.copy()
        self.last_valid_fraction = validity.copy()
        return probability
