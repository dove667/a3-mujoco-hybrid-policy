"""Replace only the large-box source X anchor with a public RGB predictor."""

import json
import os

import numpy as np
import torch
import evaluate_two10_column_anchor
from alternate_course_policy import make_candidate as make_existing_candidate
from audit_two10_source_anchor import LearnedSourceAnchor
from source_origin_inputs import rgb_inputs
from train_target_capacity_rgb_advanced import make_model


class SourceOriginAnchor(LearnedSourceAnchor):
    def __init__(self, config, weights):
        del weights
        self.config = config
        with torch.random.fork_rng(devices=[]):
            self.model = make_model().eval()
        checkpoint = os.environ['A3_SOURCE_ORIGIN_WEIGHTS']
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(saved['weights'], strict=True)
        self.input_mode = saved['input_mode']
        self.center = np.asarray(saved['center'], dtype=np.float32)
        self.scale = float(saved['scale'])

    @torch.inference_mode()
    def read(self, observation):
        images = {camera: observation[f'observation.images.{camera}']
                  for camera in ('front', 'left_wrist')}
        pixels = rgb_inputs(images, self.input_mode)[None]
        xy = self.model(pixels)[0].numpy() * self.scale + self.center
        if not np.isfinite(xy).all():
            raise ValueError('Non-finite public source-origin estimate')
        self.pose = np.asarray([float(xy[0]), float(xy[1]), 0.])
        print(json.dumps({'event': 'course_rgb_source_origin', 'input_mode': self.input_mode,
                          'source_grid_first_five_xy': xy.tolist(),
                          'control_use': 'unchanged source X bound; Y diagnostic only'}), flush=True)


def make_candidate():
    evaluate_two10_column_anchor.LearnedSourceAnchor = SourceOriginAnchor
    return make_existing_candidate()
