"""Infer initial source endpoints from public RGB and update a nominal vision template."""

from dataclasses import replace

import numpy as np
import torch
from grid_model import make_grid_model, rgb_inputs


class SourceGridReader:
    def __init__(self, checkpoint):
        with torch.random.fork_rng(devices=[]):
            self.model = make_grid_model().eval()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(saved['weights'], strict=True)
        self.center = np.asarray(saved['center'], dtype=np.float32)
        self.scale = float(saved['scale'])

    @torch.inference_mode()
    def read(self, observation):
        images = {camera: observation[f'observation.images.{camera}']
                  for camera in ('front', 'left_wrist')}
        endpoints = self.model(rgb_inputs(images, 'full')[None])[0].numpy() * self.scale + self.center
        if not np.isfinite(endpoints).all() or endpoints[2] <= endpoints[0]:
            raise ValueError('Invalid initial source-grid endpoints from public RGB')
        return endpoints


def install_source_x(vision, columns_x):
    scene = vision.config.cookie_transfer
    layout = np.asarray(scene.cookie_source_positions_m, dtype=float).copy()
    nominal_columns = np.unique(layout[:, 0])
    if len(nominal_columns) != 4 or len(columns_x) != 4:
        raise ValueError('Expected four source columns')
    for original, updated in zip(nominal_columns, columns_x, strict=True):
        layout[np.isclose(layout[:, 0], original), 0] = updated
    scene = replace(scene, cookie_source_positions_m=tuple(map(tuple, layout.tolist())),
                    source_bin_center_m=(float((columns_x[0] + columns_x[-1]) / 2), scene.source_bin_center_m[1]))
    vision.config = replace(vision.config, cookie_transfer=scene)
    vision.scene = scene
    vision.layout = layout
    vision.columns = np.asarray(columns_x, dtype=float).copy()
