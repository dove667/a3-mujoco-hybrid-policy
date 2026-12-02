"""Apply the source-window fallback before constructing the diagnostic baseline."""

import evaluate_planned_source_windows
from course_runtime import make_baseline
from source_window_fallback import choose_windows


def make_candidate():
    evaluate_planned_source_windows.choose_windows = choose_windows
    return make_baseline()
