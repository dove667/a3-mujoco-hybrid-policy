"""Confidence ranking must preserve exact packet coverage and source boundaries."""

import numpy as np
import pytest

from confidence_source_windows import select_confident_packets


def test_prefers_confident_interior_over_uncertain_edge():
    p = np.zeros(80)
    p[20] = 0.91
    p[21:27] = 0.99
    group = select_confident_packets(p, 1, 0.90)
    assert group[0]["indices"] == list(range(21, 26))


def test_exact_cardinality_beats_a_greedy_middle_window():
    p = np.zeros(80)
    p[20:40] = 0.97
    p[27:32] = 0.999
    groups = select_confident_packets(p, 4, 0.95)
    assert [g["start"] for g in groups] == [0, 5, 10, 15]
    assert len({i for g in groups for i in g["indices"]}) == 20


def test_saturated_full_source_preserves_existing_reach_order():
    groups = select_confident_packets(np.ones(80), 4, 0.95)
    assert [(g["column"], g["start"]) for g in groups] == [
        (2, 0),
        (2, 5),
        (2, 10),
        (2, 15),
    ]


def test_no_cross_column_packet_or_incomplete_result():
    p = np.zeros(80)
    p[18:23] = 0.99
    assert select_confident_packets(p, 1, 0.95) == []
    p = np.zeros(80)
    p[0:5] = 0.99
    assert select_confident_packets(p, 2, 0.95) == []


@pytest.mark.parametrize("p", [np.full(80, np.nan), np.ones(79), np.full(80, 1.1)])
def test_invalid_probabilities_rejected(p):
    with pytest.raises(ValueError):
        select_confident_packets(p, 4, 0.95)
