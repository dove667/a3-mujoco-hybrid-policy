"""A small public-feature policy over bounded placement corrections."""

import math

import torch
from torch import nn

ARCHITECTURE = "public-placement-residual-categorical-r1"
FEATURES = 20
ACTION_OFFSETS_M = ((0., 0.), (.0015, 0.), (-.0015, 0.),
                    (0., .0015), (0., -.0015))


class PlacementActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(),
                                      nn.Linear(64, 32), nn.Tanh())
        self.actor = nn.Linear(32, len(ACTION_OFFSETS_M))
        self.value = nn.Linear(32, 1)
        nn.init.zeros_(self.actor.weight)
        with torch.no_grad():
            self.actor.bias.copy_(torch.tensor([math.log(.8)] + [math.log(.05)] * 4))
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, features):
        encoded = self.features(features)
        return self.actor(encoded), self.value(encoded).squeeze(-1)
