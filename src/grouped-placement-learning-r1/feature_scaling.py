"""Scale mixed public features and fold the transform into the first linear layer."""
import copy

import torch


def fit_scaling(features, minimum_std=.02):
    if features.ndim != 2 or features.shape[1] != 20 or not torch.isfinite(features).all():
        raise ValueError("Expected finite public20 features")
    if minimum_std <= 0:
        raise ValueError("The standard-deviation floor must be positive")
    return features.mean(0), features.std(0, unbiased=False).clamp_min(minimum_std)


def fold_scaling(model, mean, scale):
    """Export W(x-mean)/scale+b as a raw-feature linear layer with the same interface."""
    if (mean.shape != (20,) or scale.shape != (20,) or (scale <= 0).any()
            or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()):
        raise ValueError("Invalid feature scaling")
    result = copy.deepcopy(model)
    first = result.features[0]
    with torch.no_grad():
        raw_weight = first.weight / scale[None]
        raw_bias = first.bias - raw_weight @ mean
        first.weight.copy_(raw_weight)
        first.bias.copy_(raw_bias)
    return result
