"""Read initial source occupancy from public RGB with a declared model architecture."""

import numpy as np
import torch
from occupancy_model import ARCHITECTURE as COARSE, make_model as make_coarse
from source_origin_inputs import rgb_inputs


def model_factory(architecture):
    if architecture == COARSE:
        return make_coarse
    if architecture == 'source_occupancy80_stride4_v1':
        from fine_occupancy_model import make_model
        return make_model
    if architecture == 'source_occupancy80_stride8_wide256_v1':
        from wide_occupancy_model import make_model
        return make_model
    raise ValueError(f'Unsupported source-occupancy architecture: {architecture}')


class SourceOccupancyReader:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        factory = model_factory(saved.get('architecture'))
        with torch.random.fork_rng(devices=[]):
            self.model = factory().eval()
        self.model.load_state_dict(saved['weights'], strict=True)

    @torch.inference_mode()
    def read(self, observation):
        images = {camera: observation[f'observation.images.{camera}']
                  for camera in ('front', 'left_wrist')}
        logits = self.model(rgb_inputs(images, 'full')[None])[0]
        if logits.shape != (80,) or not torch.isfinite(logits).all():
            raise ValueError('Invalid source-occupancy logits')
        return logits.sigmoid().numpy()
