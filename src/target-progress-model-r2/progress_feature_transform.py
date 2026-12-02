"""Normalize supported frozen visual features using training-only statistics."""

import torch


def normalize_progress_features(raw, mean, scale, active, clip=8.0):
    normalized = (raw - mean) / scale
    return torch.where(active, normalized, torch.zeros_like(normalized)).clamp(
        -clip, clip
    )


def support_excursion_fraction(raw, mean, scale, active, clip=8.0):
    excursion = torch.where(
        active,
        ((raw - mean) / scale).abs() > clip,
        (raw - mean).abs() > 1e-3,
    )
    return excursion.float().mean(-1)
