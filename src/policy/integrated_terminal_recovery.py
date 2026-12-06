"""Combine reported source-window and target-channel recovery in one actor."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from terminal_gap_window import TerminalMeasuredGapWindow
from terminal_source_probe import TerminalSourceProbe
from terminal_target_channel import TerminalTargetChannel


class IntegratedTerminalRecovery(TerminalMeasuredGapWindow, TerminalTargetChannel):
    review_failed_observation_window = True


class IntegratedSourceAndTargetRecovery(TerminalMeasuredGapWindow, TerminalSourceProbe):
    review_failed_observation_window = True


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedSourceAndTargetRecovery)


def make_without_source_probe():
    install_base_geometry_hook()
    return configured(IntegratedTerminalRecovery)
