"""Score current front RGB at a retained, learned initial source lattice."""

import numpy as np
import torch


class FrontGridScope:
    def __init__(self, reader, endpoints):
        self.endpoints = np.asarray(endpoints, dtype=float).copy()
        if (
            self.endpoints.shape != (4,)
            or not np.isfinite(self.endpoints).all()
            or self.endpoints[2] <= self.endpoints[0]
        ):
            raise ValueError("Require a finite initial learned world grid")
        self.reader = reader
        self.original_read = reader.read
        self.installed_read = self.read
        self.calls = 0
        reader.read = self.installed_read

    @torch.inference_mode()
    def read(self, observation):
        reader = self.reader
        patches, validity, _ = reader.sampler.sample(
            observation["observation.images.front"], self.endpoints
        )
        tensor = (
            torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
        )
        scores = reader.model(tensor).sigmoid().numpy()
        if scores.shape != (80,) or not np.isfinite(scores).all():
            raise ValueError("Invalid current front patch scores")
        scores[validity < 0.95] = 0.5
        reader.last_endpoints = self.endpoints.copy()
        reader.last_valid_fraction = validity.copy()
        if hasattr(reader, "read_calls"):
            reader.read_calls += 1
        self.calls += 1
        return scores

    def restore(self):
        if self.reader.read is not self.installed_read:
            raise ValueError("Source reader changed outside retained-grid scope")
        self.reader.read = self.original_read
