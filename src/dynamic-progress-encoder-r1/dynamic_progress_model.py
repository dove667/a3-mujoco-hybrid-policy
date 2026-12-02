"""Fine-tune dynamic count features while retaining public RGB-only inputs."""

import hashlib
from pathlib import Path

import torch
from progress_count_model import FrozenProgressVisual
from progress_distribution import GeometryCountDistribution, summarize_distribution
from progress_feature_transform import normalize_progress_features
from target_scene_model import public_rgb_tensor
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "public_dynamic_count_encoder_v1"


class VisualProgressCount(nn.Module):
    def __init__(self, encoder, saved, *, train_encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(train_encoder)
        self.head = GeometryCountDistribution()
        self.head.load_state_dict(saved["head"])
        for key in ["feature_mean", "feature_scale", "active_features"]:
            self.register_buffer(key, saved[key].clone())
        self.clip = float(saved["feature_clip"])

    def forward(self, images, frozen_probability_two):
        features = torch.cat((self.encoder(images), frozen_probability_two), dim=-1)
        normalized = normalize_progress_features(
            features, self.feature_mean, self.feature_scale, self.active_features, self.clip)
        return self.head(normalized)


def count_loss(logits, counts, present):
    selected = present.bool()
    if not selected.any():
        raise ValueError("No labeled target instances")
    truth = counts[selected].long()
    prediction = logits[selected]
    exact = F.cross_entropy(prediction, truth)
    predicted_cdf = prediction.softmax(-1).cumsum(-1)
    target_cdf = F.one_hot(truth, 21).float().cumsum(-1)
    return exact + (predicted_cdf - target_cdf).square().mean()


def warm_model(head_checkpoint, *, train_encoder):
    saved = torch.load(head_checkpoint, map_location="cpu", weights_only=True)
    encoder_path = Path(saved["encoder_path"])
    with encoder_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != saved["encoder_sha256"]:
            raise ValueError("Initial RGB encoder differs")
    visual = FrozenProgressVisual(encoder_path)
    return VisualProgressCount(visual.encoder, saved, train_encoder=train_encoder)


class DynamicProgressReader:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["architecture"] != ARCHITECTURE:
            raise ValueError("Unknown dynamic progress architecture")
        for path_key, hash_key in [
                ("encoder_path", "encoder_sha256"), ("initial_head_path", "initial_head_sha256")]:
            with Path(saved[path_key]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != saved[hash_key]:
                    raise ValueError("Frozen public feature source differs")
        self.frozen_scene = FrozenProgressVisual(Path(saved["encoder_path"]))
        self.model = warm_model(saved["initial_head_path"], train_encoder=False).eval()
        self.model.load_state_dict(saved["model"], strict=True)

    @torch.inference_mode()
    def read(self, observation):
        images = public_rgb_tensor(observation)[None]
        # Cardinality remains the original RGB classifier's output in both arms.
        probability_two = self.frozen_scene.encode_tensor(images)[:, -1:]
        summary = summarize_distribution(self.model(images, probability_two))
        return {
            "expected_contained_counts": summary["expected_count"][0].tolist(),
            "modal_contained_counts": summary["modal_count"][0].tolist(),
            "modal_probabilities": summary["modal_probability"][0].tolist(),
            "count_probabilities": summary["probability"][0].tolist(),
            "probability_two_targets": float(probability_two[0, 0]),
        }
