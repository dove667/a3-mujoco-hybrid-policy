"""Retain initial RGB target XY until the first placement can move the box."""

import json
import os

import numpy as np
from alternate_course_policy import make_candidate as make_existing_candidate
from target_origin_policy import InitialTargetOrigin, ORIGINAL_FIT_BOXES
from v10_leaves_17e0363838a9.two10_inner.perception import VisionEstimator

CONTACT_STAGES = {'PLACE', 'OPEN', 'RELEASE_LIFT', 'RETRACT', 'VERIFY', 'TARGET_OBSERVE'}


def apply_precontact_prior(vision, boxes):
    if vision.v6_request_stage in CONTACT_STAGES:
        vision.initial_target_prior_live = False
    if not vision.initial_target_prior_live:
        return boxes
    xy = vision.initial_target_prior_xy
    for box in (boxes['target_box'], vision.v6_target_anchor):
        if box is not None:
            box['center'] = np.asarray(box['center']).copy()
            box['center'][:2] = xy
            box['position_source'] = 'initial RGB prior before first placement contact'
    return boxes


def fit_boxes_with_precontact_prior(self, observation, cameras):
    if self.boxes is None:
        reader = InitialTargetOrigin(os.environ['A3_TARGET_ORIGIN_WEIGHTS'])
        self.initial_target_prior_xy = reader.read(observation)
        self.initial_target_prior_live = True
        print(json.dumps({'event': 'initial_target_precontact_prior',
                          'xy': self.initial_target_prior_xy.tolist(),
                          'release_condition': 'first placement/contact phase; later tracking unchanged'}), flush=True)
    boxes = ORIGINAL_FIT_BOXES(self, observation, cameras)
    return apply_precontact_prior(self, boxes)


def make_candidate():
    VisionEstimator._fit_boxes = fit_boxes_with_precontact_prior
    return make_existing_candidate()
