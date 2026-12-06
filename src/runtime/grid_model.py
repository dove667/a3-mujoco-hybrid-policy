"""RGB source-grid endpoints and offline labels for variable column spacing."""

import numpy as np
from torch import nn

from source_origin_inputs import rgb_inputs
from train_target_capacity_rgb_advanced import make_model

CENTER = (.10, .25, .25, .25)
SCALE = .03


def make_grid_model():
    model = make_model()
    model[-1] = nn.Linear(64, 4)
    return model


def offline_endpoints(scene, metadata):
    layout = np.asarray(scene.cookie_source_positions_m)
    columns = np.unique(layout[:, 0])
    if len(columns) != 4:
        raise ValueError('Expected four source-grid columns')
    translation = np.asarray(metadata['source_bin_position'][:2]) - np.asarray(scene.source_bin_center_m)
    ends = [layout[np.isclose(layout[:, 0], column)][:5].mean(0) + translation
            for column in (columns[0], columns[-1])]
    return np.concatenate(ends).astype(np.float32)


def interpolate_columns(endpoints):
    import torch
    fractions = torch.linspace(0, 1, 4, device=endpoints.device)[None, :, None]
    return endpoints[:, None, :2] + fractions * (endpoints[:, None, 2:] - endpoints[:, None, :2])
