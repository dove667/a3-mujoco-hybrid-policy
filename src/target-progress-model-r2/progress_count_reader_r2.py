"""Read RGB-only progress with bounded frozen-feature extrapolation."""

import torch
from progress_count_model import PublicProgressReader
from progress_feature_transform import (
    normalize_progress_features,
    support_excursion_fraction,
)


class PublicProgressReaderR2(PublicProgressReader):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.active = saved["active_features"]
        self.clip = saved["feature_clip"]

    @torch.inference_mode()
    def read(self, observation):
        features = self.encoder.encode_observation(observation)
        normalized = normalize_progress_features(
            features, self.mean, self.scale, self.active, self.clip
        )
        contained, valid = self.head(normalized, features[:, -1])
        return {
            "contained_counts": contained[0].tolist(),
            "valid_counts": valid[0].tolist(),
            "probability_two_targets": float(features[0, -1]),
            "support_excursion_fraction": float(
                support_excursion_fraction(
                    features, self.mean, self.scale, self.active, self.clip
                )[0]
            ),
        }
