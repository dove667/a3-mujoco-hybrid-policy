"""Separate source-orientation scope and grasp-anchored placement planning."""

import os
import cv2
import torch
import course_runtime
import evaluate_planned_source_windows
import small_grid_policy as grid
from general_upright_policy import AllSmallDiagnostic
from grid_runtime import SourceGridReader
from grid_upright_policy import GridUprightDiagnostic
from public_controller_readout import policy_controller
from source_window_fallback import choose_windows
from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy
from anchored_planning import SourceAnchorPlanning


class AnchorPlanningMixin:
    def __init__(self, *args, **kwargs):
        self.source_anchor_planning = None
        self.initial_source_endpoints = None
        super().__init__(*args, **kwargs)

    def start(self, observation):
        super().start(observation)
        if self.events[0]['capacity'] == 10:
            self.initial_source_endpoints = SourceGridReader(
                os.environ['A3_SOURCE_GRID_WEIGHTS']).read(observation)

    def act(self, observation, task=''):
        action = super().act(observation, task)
        if self.events[0]['capacity'] != 10 or self.source_anchor_planning is not None:
            return action
        control = policy_controller(self)
        active = getattr(self.inner, 'active', None)
        transfer = getattr(active, 'transfer', None)
        if control is not None and transfer is not None:
            self.source_anchor_planning = SourceAnchorPlanning(
                control, transfer.vision, self.reference, self.initial_source_endpoints,
                self.events.append)
        return action

    def close(self):
        if getattr(self, 'source_anchor_planning', None) is not None:
            self.source_anchor_planning.restore()
            self.source_anchor_planning = None
        self.initial_source_endpoints = None
        super().close()


class SameColumnAnchorDiagnostic(AnchorPlanningMixin, GridUprightDiagnostic):
    pass


class AllSmallAnchorDiagnostic(AnchorPlanningMixin, AllSmallDiagnostic):
    pass


def build_policy(diagnostic_class):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for kind, original in grid.ORIGINAL_RESETS.items():
        kind.reset = grid.wrap_grid_reset(original)
    UnifiedVisualCapacityPolicy.start = grid.start_with_initial_grid
    evaluate_planned_source_windows.choose_windows = choose_windows
    course_runtime.DiagnosticBaseline = diagnostic_class
    return course_runtime.make_baseline()


def make_same_column_anchor():
    return build_policy(SameColumnAnchorDiagnostic)


def make_all_small_anchor():
    return build_policy(AllSmallAnchorDiagnostic)


def make_same_column_baseline():
    from grid_upright_policy import make_candidate
    return make_candidate()


def make_all_small_baseline():
    from general_upright_policy import make_candidate
    return make_candidate()
