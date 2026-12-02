"""Read an initial RGB upright posterior with a declared supervised target."""

import numpy as np
import torch
from occupancy_runtime import SourceOccupancyReader


class UprightGridReader:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("target_name") != "active_and_tilt_at_most_3deg_v1":
            raise ValueError("Expected an available/upright checkpoint, not occupancy-only weights")
        self.reader = SourceOccupancyReader(checkpoint)

    def read(self, observation):
        return self.reader.read(observation)


def window_score(probability, indices):
    values = np.asarray(probability)
    indices = tuple(indices)
    if (values.shape != (80,) or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError("Expected 80 finite probabilities")
    if (len(indices) != 5 or any(not isinstance(x, (int, np.integer)) for x in indices)
            or indices[0] < 0 or indices[-1] >= 80
            or indices != tuple(range(indices[0], indices[0] + 5))
            or indices[0] // 20 != indices[-1] // 20):
        return None
    return float(values[list(indices)].min())
