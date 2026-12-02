"""Compare all-small upright confirmation with the earlier same-column gate."""

import cv2
import torch
import course_runtime
import evaluate_planned_source_windows
import small_grid_policy as grid
from alternate_course_policy import AlternateFinalSourceMixin
from small_source_upright import SmallSourceUprightPolicy
from source_window_fallback import choose_windows
from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy


class AllSmallDiagnostic(AlternateFinalSourceMixin, SmallSourceUprightPolicy):
    """Add upright confirmation to the frozen source geometry candidate."""


def make_candidate():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for kind, original in grid.ORIGINAL_RESETS.items():
        kind.reset = grid.wrap_grid_reset(original)
    UnifiedVisualCapacityPolicy.start = grid.start_with_initial_grid
    evaluate_planned_source_windows.choose_windows = choose_windows
    course_runtime.DiagnosticBaseline = AllSmallDiagnostic
    return course_runtime.make_baseline()


def make_baseline():
    from grid_upright_policy import make_candidate as same_column_candidate
    return same_column_candidate()
