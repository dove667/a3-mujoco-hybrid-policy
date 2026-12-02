"""Test learned source geometry as a fitting seed before local visual alignment."""

import json
import numpy as np
import evaluate_two10_column_anchor
from alternate_course_policy import make_candidate as make_existing_candidate
from source_origin_policy import SourceOriginAnchor

ORIGINAL_ESTIMATE = evaluate_two10_column_anchor.AnchoredInner.estimate_with_anchor
MODE = None
PHASES = evaluate_two10_column_anchor.AnchoredInner.SOURCE_STAGES | {'DESCEND'}


def seeded_estimate(self, observation, request):
    control = self.policy.active.controller
    if control.batch_index != 0 or request['stage'] not in PHASES or max(control._touch(observation)) >= .15:
        return ORIGINAL_ESTIMATE(self, observation, request)
    vision = self.policy.active.vision
    native = vision._fit_selected_group
    column = int(request['source_column'])
    start = int(request['source_start_index'])

    def fit_with_origin(obs, cameras, centers, indices, source_error, allow_tilt=True):
        if not len(indices):
            return native(obs, cameras, centers, indices, source_error, allow_tilt)
        target = self.anchor.group_xy(column, start, len(indices))
        current = centers[indices, :2].mean(0)
        delta = target - current
        if MODE == 'x':
            delta[1] = 0.
        seeded = centers.copy()
        selected_column = np.flatnonzero(np.isclose(vision.layout[:, 0], vision.columns[column - 1]))
        seeded[selected_column, :2] += delta
        if not getattr(self, 'source_seed_logged', False):
            self.source_seed_logged = True
            print(json.dumps({'event': 'seed_source_geometry_from_rgb', 'mode': MODE,
                              'delta_xy_m': delta.tolist(), 'target_xy': target.tolist(),
                              'source_column': column, 'basis': 'public RGB source-origin predictor plus nominal CAD'}), flush=True)
        return native(obs, cameras, seeded, indices, source_error, allow_tilt)

    vision._fit_selected_group = fit_with_origin
    try:
        return ORIGINAL_ESTIMATE(self, observation, request)
    finally:
        vision._fit_selected_group = native


def make(mode):
    global MODE
    MODE = mode
    evaluate_two10_column_anchor.LearnedSourceAnchor = SourceOriginAnchor
    evaluate_two10_column_anchor.AnchoredInner.estimate_with_anchor = seeded_estimate
    return make_existing_candidate()


def make_x():
    return make('x')


def make_xy():
    return make('xy')
