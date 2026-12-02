"""Match stride4 model size while retaining the coarser stride8 feature map."""

from torch import nn
from occupancy_model import make_model as make_coarse_model

ARCHITECTURE = 'source_occupancy80_stride8_wide256_v1'


def make_model():
    model = make_coarse_model()
    model[7] = nn.Linear(48 * 12 * 16, 256)
    model[10] = nn.Linear(256, 80)
    return model
