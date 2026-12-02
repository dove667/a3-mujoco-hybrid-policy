"""Test learned source translation and column spacing on the small-capacity branch."""

import json
import os

import numpy as np
import evaluate_planned_source_windows
from alternate_course_policy import make_candidate as make_existing_candidate
from grid_runtime import SourceGridReader, install_source_x
from source_window_fallback import choose_windows
from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator as LegacyVision
from v10_leaves_17e0363838a9.two5_inner.perception import VisionEstimator as InnerVision

ORIGINAL_START = UnifiedVisualCapacityPolicy.start
ORIGINAL_RESETS = {kind: kind.reset for kind in (LegacyVision, InnerVision)}
ACTIVE_SOURCE_X = None


def wrap_grid_reset(original_reset):
    def reset(vision, context=None):
        if not hasattr(vision, '_nominal_source_config'):
            vision._nominal_source_config = vision.config
        vision.config = vision._nominal_source_config
        vision.scene = vision.config.cookie_transfer
        vision.layout = np.asarray(vision.scene.cookie_source_positions_m, dtype=float)
        vision.columns = np.unique(vision.layout[:, 0])
        original_reset(vision, context)
        if ACTIVE_SOURCE_X is not None:
            install_source_x(vision, ACTIVE_SOURCE_X)
    return reset


def start_with_initial_grid(self, observation):
    global ACTIVE_SOURCE_X
    capacity, _ = self.choose_capacity(observation)
    ACTIVE_SOURCE_X = None
    if capacity == 10:
        reader = SourceGridReader(os.environ['A3_SOURCE_GRID_WEIGHTS'])
        endpoints = reader.read(observation)
        ACTIVE_SOURCE_X = np.linspace(float(endpoints[0]), float(endpoints[2]), 4)
        print(json.dumps({'event': 'learn_initial_source_column_geometry',
                          'columns_x': ACTIVE_SOURCE_X.tolist(),
                          'scope': 'small branch, initial RGB only; visual Y and later fitting unchanged'}), flush=True)
    return ORIGINAL_START(self, observation)


def make_baseline():
    evaluate_planned_source_windows.choose_windows = choose_windows
    return make_existing_candidate()


def make_candidate():
    for kind, original in ORIGINAL_RESETS.items():
        kind.reset = wrap_grid_reset(original)
    UnifiedVisualCapacityPolicy.start = start_with_initial_grid
    return make_baseline()
