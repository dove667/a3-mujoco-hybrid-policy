"""Read initial target occupancy from public front RGB without random-stream effects."""

from pathlib import Path

import cv2
import numpy as np
import torch

from prefill_context_model import ARCHITECTURE, CLASSES, PrefillContextModel


class PrefillContextReader:
    def __init__(self, checkpoint):
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if saved["architecture"] != ARCHITECTURE or tuple(saved["classes"]) != CLASSES:
            raise ValueError("Unsupported occupancy checkpoint")
        if saved["activation_threshold"] != .95:
            raise ValueError("The frozen pilot requires the preregistered .95 threshold")
        with torch.random.fork_rng(devices=[]):
            self.model = PrefillContextModel().eval()
        self.model.load_state_dict(saved["weights"])

    @torch.inference_mode()
    def read(self, observation, capacity):
        image = np.asarray(observation["observation.images.front"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Require public uint8 RGB")
        height, width = image.shape[:2]
        crop = image[round(height * .43):round(height * .72),
                     round(width * .12):round(width * .44)]
        full = torch.from_numpy(cv2.resize(image, (160, 128))).permute(2, 0, 1)[None].float() / 255
        local = torch.from_numpy(cv2.resize(crop, (64, 64))).permute(2, 0, 1)[None].float() / 255
        probability = self.model(full, local).softmax(-1)[0]
        label = int(probability.argmax())
        route = capacity == 10 and label in (1, 2) and float(probability[label]) >= .95
        return {"probabilities": probability.tolist(), "class": label,
                "occupied_column": label if route else None,
                "source": "public_front_rgb_context", "activation_threshold": .95}
