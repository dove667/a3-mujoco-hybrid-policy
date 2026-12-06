"""Predict source-position presence from public RGB without task identifiers."""

import numpy as np
from torch import nn

ARCHITECTURE = 'source_occupancy80_v1'


def make_model():
    # Match the public RGB localization backbone so its weights can initialize training.
    return nn.Sequential(
        nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(48 * 12 * 16, 64), nn.ReLU(),
        nn.Dropout(.1), nn.Linear(64, 80))


def confirmed_windows(probability, count, threshold):
    values = np.asarray(probability)
    if (values.shape != (80,) or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
            or count not in range(1, 6) or not 0 < threshold < 1):
        raise ValueError('Require 80 probabilities, count1..5 and a probability threshold')
    rows = []
    for column in range(4):
        for start in range(21 - count):
            indices = list(range(column * 20 + start, column * 20 + start + count))
            confidence = float(values[indices].min())
            if confidence >= threshold:
                rows.append({'column': column + 1, 'start': start, 'indices': indices,
                             'count': count, 'confidence': confidence})
    return rows
