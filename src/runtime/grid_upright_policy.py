"""Isolate the interaction of source geometry and wrist upright confirmation."""

import cv2
import torch
import course_runtime
import evaluate_planned_source_windows
from source_window_fallback import choose_windows
import small_grid_policy as grid
from alternate_course_policy import AlternateFinalSourceMixin
from neural_same_column_policy import NeuralSameColumnPolicy
from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy


class GridUprightDiagnostic(AlternateFinalSourceMixin, NeuralSameColumnPolicy):
    """Keep the existing large branch and confirm small same-column geometry."""


def make_candidate():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for kind, original in grid.ORIGINAL_RESETS.items():
        kind.reset = grid.wrap_grid_reset(original)
    UnifiedVisualCapacityPolicy.start = grid.start_with_initial_grid
    evaluate_planned_source_windows.choose_windows = choose_windows
    course_runtime.DiagnosticBaseline = GridUprightDiagnostic
    return course_runtime.make_baseline()


def make_neural_only():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    evaluate_planned_source_windows.choose_windows = choose_windows
    course_runtime.DiagnosticBaseline = GridUprightDiagnostic
    return course_runtime.make_baseline()


def make_baseline():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return grid.make_baseline()


def make_grid_only():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return grid.make_candidate()
