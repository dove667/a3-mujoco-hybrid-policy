"""Favor a shorter lateral move among similarly confident gap replacements."""

from dual_target_continuation import install_base_geometry_hook
from gap_window_trial import fresh_gap_windows
from high_gap_return import HighGapReturn
from multitarget_policy import configured


HIGH_CONFIDENCE = .99
SCORE_TIE_WIDTH = .001


def choose_gap_window(candidates, source_column):
    if not candidates:
        return None, None
    _, default = min(candidates, key=lambda item: item[0])
    best_score = float(default["confidence"])
    if best_score < HIGH_CONFIDENCE:
        return default, default
    near_equal = [item for item in candidates
                  if float(item[1]["confidence"]) >= max(HIGH_CONFIDENCE, best_score - SCORE_TIE_WIDTH)]
    _, chosen = min(near_equal, key=lambda item: (abs(item[1]["column"] - source_column), item[0]))
    return chosen, default


class AdjacentGapWindow(HighGapReturn):
    def choose_gap_replacement(self, geometry, reserved, presence, posture, wrist_xy, source_column):
        candidates = fresh_gap_windows(geometry, reserved, presence, posture, wrist_xy)
        chosen, default = choose_gap_window(candidates, source_column)
        if chosen is not default:
            self.emit_neural({
                "event": "prefer_adjacent_source_for_confirmed_gap",
                "batch": geometry.control.batch_index,
                "source_column": source_column,
                "default": default,
                "selected_group": chosen,
            })
        return chosen


def make_candidate():
    install_base_geometry_hook()
    return configured(AdjacentGapWindow)
