"""Look for a complete final packet in a previously unused source column."""

import numpy as np

from adjacent_gap_window import AdjacentGapWindow, SCORE_TIE_WIDTH
from dual_target_continuation import install_base_geometry_hook
from gap_window_trial import GAP_FAILURE
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from terminal_alternate_source import (
    MINIMUM_FRESH_PRESENCE,
    MINIMUM_FRESH_UPRIGHT,
    MINIMUM_INITIAL_PRESENCE,
    TerminalAlternateSource,
)


def choose_complete_terminal_window(initial, presence, upright, blocked):
    inputs = (initial, presence, upright)
    if any(np.shape(scores) != (80,) or not np.isfinite(scores).all() for scores in inputs):
        return None

    confirmed = np.minimum.reduce(inputs)
    candidates = []
    for group in confirmed_windows(confirmed, 5, MINIMUM_FRESH_PRESENCE):
        if group["column"] in blocked:
            continue
        indices = group["indices"]
        present = float(min(presence[indices]))
        standing = float(min(upright[indices]))
        if min(initial[indices]) >= MINIMUM_INITIAL_PRESENCE and standing >= MINIMUM_FRESH_UPRIGHT:
            candidates.append((group, present, standing))
    if not candidates:
        return None

    highest = max(group["confidence"] for group, _, _ in candidates)
    comparable = [item for item in candidates if item[0]["confidence"] >= highest - SCORE_TIE_WIDTH]
    return min(comparable, key=lambda item: (item[0]["start"], -item[0]["confidence"], item[0]["column"]))


class TerminalGapWindow(TerminalAlternateSource, AdjacentGapWindow):
    def choose_terminal_source(self, initial, presence, upright, blocked, observation):
        return choose_complete_terminal_window(initial, presence, upright, blocked)


class TerminalMeasuredGapWindow(TerminalGapWindow):
    """Review an alternate window when native reassociation repeatedly fails."""

    terminal_source_failures = TerminalGapWindow.terminal_source_failures | {GAP_FAILURE}


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalGapWindow)


def make_measured_gap_candidate():
    install_base_geometry_hook()
    return configured(TerminalMeasuredGapWindow)
