"""Load a placement policy and choose corrections without task IDs or scene seeds."""

import numpy as np
import torch

from placement_actor import ARCHITECTURE, ACTION_OFFSETS_M, FEATURES, PlacementActor


class PlacementChooser:
    def __init__(self, checkpoint, stochastic=False, sampling_seed=0):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved["architecture"] != ARCHITECTURE or saved["features"] != FEATURES
                or saved["offsets_m"] != list(ACTION_OFFSETS_M)):
            raise ValueError("Placement policy contract differs from this implementation")
        with torch.random.fork_rng(devices=[]):
            self.model = PlacementActor().eval()
        self.model.load_state_dict(saved["weights"])
        self.stochastic = stochastic
        self.generator = torch.Generator().manual_seed(sampling_seed)

    def __call__(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.shape != (FEATURES,) or not np.isfinite(values).all():
            raise ValueError("Require twenty finite public features")
        with torch.inference_mode():
            logits, value = self.model(torch.from_numpy(values)[None])
            probabilities = logits.softmax(-1)[0]
            action = (int(torch.multinomial(probabilities, 1, generator=self.generator))
                      if self.stochastic else int(logits[0].argmax()))
            log_probability = float(logits.log_softmax(-1)[0, action])
        return {"action": action, "log_probability": log_probability, "value": float(value[0]),
                "selection_mode": "stochastic_training" if self.stochastic else "greedy_evaluation"}
