"""Preserve disabled/small plans and saturated unchanged objects."""

import numpy as np

from confidence_plan_switch import select_initial_plan
from occupancy_windows import select_disjoint_windows


def test_disabled_and_two_packet_plans_are_preserved():
    p = np.ones(80)
    original = [{"sentinel": "parent"}]
    for packets, enabled in [(4, False), (2, True)]:
        value, event = select_initial_plan(
            p, packets, 0.95, lambda *args: original, enabled
        )
        assert value is original and event is None


def test_unchanged_full_source_returns_original_object():
    p = np.ones(80)
    original = select_disjoint_windows(p, 4, 0.95)
    value, event = select_initial_plan(p, 4, 0.95, lambda *args: original, True)
    assert value is original
    assert not event["changed"]


def test_four_column_uncertainty_can_use_bounded_fallback():
    p = np.zeros(80)
    for column in range(4):
        p[column * 20 + 2 : column * 20 + 7] = 0.99
    p[2] = 0.93
    assert select_disjoint_windows(p, 4, 0.95) == []
    value, event = select_initial_plan(p, 4, 0.95, select_disjoint_windows, True)
    assert len(value) == 4
    assert event["used_threshold"] == 0.90
    assert min(g["confidence"] for g in value) >= 0.90
    assert len({i for g in value for i in g["indices"]}) == 20
