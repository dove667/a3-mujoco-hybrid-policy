"""Public RGB geometry-count probabilities without native-validity claims."""

import hashlib
from pathlib import Path

import torch
from progress_count_model import FrozenProgressVisual
from progress_distribution import GeometryCountDistribution, summarize_distribution
from progress_feature_transform import normalize_progress_features


class PublicGeometryCountReader:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        encoder_path = Path(saved["encoder_path"])
        with encoder_path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != saved["encoder_sha256"]
            ):
                raise ValueError("Frozen RGB encoder differs")
        self.encoder = FrozenProgressVisual(encoder_path)
        self.head = GeometryCountDistribution().eval()
        self.head.load_state_dict(saved["head"])
        self.mean = saved["feature_mean"]
        self.scale = saved["feature_scale"]
        self.active = saved["active_features"]
        self.clip = saved["feature_clip"]

    @torch.inference_mode()
    def read(self, observation):
        raw = self.encoder.encode_observation(observation)
        features = normalize_progress_features(
            raw, self.mean, self.scale, self.active, self.clip
        )
        summary = summarize_distribution(self.head(features))
        return {
            "expected_contained_counts": summary["expected_count"][0].tolist(),
            "modal_contained_counts": summary["modal_count"][0].tolist(),
            "modal_probabilities": summary["modal_probability"][0].tolist(),
            "count_probabilities": summary["probability"][0].tolist(),
            "probability_two_targets": float(raw[0, -1]),
        }
