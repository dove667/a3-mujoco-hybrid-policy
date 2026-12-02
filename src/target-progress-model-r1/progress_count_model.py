"""RGB-only target progress counts with a frozen scene encoder."""

import hashlib
from pathlib import Path

import torch
from target_scene_model import make_model, public_rgb_tensor
from torch import nn
from torch.nn import functional as F


class ProgressHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(65, 64), nn.ReLU(), nn.Linear(64, 4))
        with torch.no_grad():
            self.layers[-1].bias[:2].fill_(-3)
            self.layers[-1].bias[2:].fill_(3)

    def forward(self, normalized_features, probability_two):
        raw = self.layers(normalized_features)
        present = torch.stack(
            (torch.ones_like(probability_two), probability_two), dim=1
        )
        contained = 20 * F.softplus(raw[:, :2]) * present
        valid = contained * raw[:, 2:].sigmoid()
        return contained, valid


class FrozenProgressVisual:
    def __init__(self, checkpoint):
        self.visual = make_model().eval()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.visual.load_state_dict(saved["weights"])
        self.visual.requires_grad_(False)
        self.encoder = nn.Sequential(*list(self.visual.children())[:9]).eval()
        self.scene_output = self.visual[-1]

    @torch.inference_mode()
    def encode_tensor(self, images):
        features = self.encoder(images)
        probability_two = self.scene_output(features)[:, :2].softmax(-1)[:, 1:2]
        return torch.cat((features, probability_two), dim=1)

    def encode_observation(self, observation):
        # This reads only front/left-wrist RGB from the supplied public observation.
        return self.encode_tensor(public_rgb_tensor(observation)[None])


class PublicProgressReader:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        encoder_path = Path(saved["encoder_path"])
        with encoder_path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != saved["encoder_sha256"]:
            raise ValueError("Frozen visual encoder differs")
        self.encoder = FrozenProgressVisual(encoder_path)
        self.head = ProgressHead().eval()
        self.head.load_state_dict(saved["head"])
        self.mean, self.scale = saved["feature_mean"], saved["feature_scale"]

    @torch.inference_mode()
    def read(self, observation):
        features = self.encoder.encode_observation(observation)
        contained, valid = self.head(
            (features - self.mean) / self.scale, features[:, -1]
        )
        return {
            "contained_counts": contained[0].tolist(),
            "valid_counts": valid[0].tolist(),
            "probability_two_targets": float(features[0, -1]),
        }
