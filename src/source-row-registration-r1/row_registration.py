"""Estimate a bounded camera-based residual along the source rows."""

import numpy as np
import torch


@torch.inference_mode()
def row_features(front, endpoints, sampler, presence_model):
    patches, valid, _ = sampler.sample(front, endpoints)
    image = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
    score = presence_model(image).sigmoid().numpy()
    observed = (score >= .98) & (valid >= .95)
    if int(observed.sum()) < 5:
        return None
    values = patches[observed, :, 6:26].astype(np.float64) / 255
    brightness = values.max(axis=-1).mean(axis=-1)
    chroma = (values.max(axis=-1) - values.min(axis=-1)).mean(axis=-1)
    features = []
    for profile in (brightness, chroma):
        centered = profile - profile.mean(axis=1, keepdims=True)
        normalized = centered / np.maximum(centered.std(axis=1, keepdims=True), .04)
        features.extend((np.median(normalized, axis=0), normalized.mean(axis=0)))
    return np.concatenate(features)


def row_axis(endpoints):
    broad = np.asarray(endpoints[2:] - endpoints[:2], dtype=float)
    return np.array([-broad[1], broad[0]]) / np.linalg.norm(broad)


def corrected_endpoints(endpoints, residual_mm):
    shift = np.clip(residual_mm, -3, 3) * .001 * row_axis(endpoints)
    return endpoints + np.tile(shift, 2)


def estimate(features, coefficients):
    if features is None:
        return 0.0
    standardized = (features - coefficients["center"]) / coefficients["scale"]
    return float(np.clip(standardized @ coefficients["weights"] + coefficients["intercept"], -3, 3))
