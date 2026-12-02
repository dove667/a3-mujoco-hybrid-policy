"""Seed the first large-box visual fit with initial public-RGB target geometry."""

from dataclasses import replace
import json
import os

import numpy as np
import torch

from alternate_course_policy import make_candidate as make_existing_candidate
from target_origin_inputs import rgb_inputs
from train_target_capacity_rgb_advanced import make_model
from v10_leaves_17e0363838a9.two10_inner.perception import VisionEstimator

ORIGINAL_FIT_BOXES = VisionEstimator._fit_boxes


class InitialTargetOrigin:
    def __init__(self, checkpoint):
        with torch.random.fork_rng(devices=[]):
            self.model = make_model().eval()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(saved['weights'], strict=True)
        self.input_mode = saved['input_mode']
        self.center = np.asarray(saved['center'], dtype=np.float32)
        self.scale = float(saved['scale'])

    @torch.inference_mode()
    def read(self, observation):
        images = {camera: observation[f'observation.images.{camera}']
                  for camera in ('front', 'left_wrist')}
        prediction = self.model(rgb_inputs(images, self.input_mode)[None])[0].numpy()
        xy = prediction * self.scale + self.center
        if not np.isfinite(xy).all():
            raise ValueError('Non-finite target origin predicted from public RGB')
        return xy


def seed_first_target_fit(self, observation, cameras):
    if self.boxes is not None:
        return ORIGINAL_FIT_BOXES(self, observation, cameras)
    reader = InitialTargetOrigin(os.environ['A3_TARGET_ORIGIN_WEIGHTS'])
    xy = reader.read(observation)
    original_scene = self.scene
    position = (*xy.tolist(), original_scene.target_bin_world_position_m[2])
    self.scene = replace(original_scene, target_bin_world_position_m=position)
    try:
        boxes = ORIGINAL_FIT_BOXES(self, observation, cameras)
    finally:
        self.scene = original_scene
    print(json.dumps({'event': 'seed_initial_target_fit_from_rgb', 'predicted_xy': xy.tolist(),
                      'fitted_center': boxes['target_box']['center'].tolist(),
                      'scope': 'first visual fit only; subsequent tracking unchanged'}), flush=True)
    return boxes


def make_candidate():
    VisionEstimator._fit_boxes = seed_first_target_fit
    return make_existing_candidate()
