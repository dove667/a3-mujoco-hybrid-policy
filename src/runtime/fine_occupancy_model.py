"""Retain a 24x32 feature map for source-position presence prediction."""

from torch import nn
from occupancy_model import make_model as make_coarse_model

ARCHITECTURE = 'source_occupancy80_stride4_v1'


def make_model():
    model = make_coarse_model()
    model[4].stride = (1, 1)
    model[7] = nn.Linear(48 * 24 * 32, 64)
    return model
