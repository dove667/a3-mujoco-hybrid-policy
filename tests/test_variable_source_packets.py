"""Exercise quantity planning on separated stock and constrained source windows."""

import numpy as np
import pytest
from variable_source_packets import select_variable_packets


def check_plan(plan, required):
    ids = [i for p in plan for i in p["indices"]]
    assert len(ids) == len(set(ids)) == required
    for packet in plan:
        indices = packet["indices"]
        assert 1 <= packet["count"] <= 5
        assert len(indices) == packet["count"]
        assert indices == list(range(indices[0], indices[0] + len(indices)))
        assert indices[0] // 20 == indices[-1] // 20


def test_sparse_one_two_three_four_can_be_exhausted():
    probability = np.zeros(80)
    for column, count in enumerate([1, 2, 3, 4]):
        probability[column * 20 : column * 20 + count] = 1
    plan = select_variable_packets(probability, 10)
    check_plan(plan, 10)
    assert sorted(p["count"] for p in plan) == [1, 2, 3, 4]
    assert (
        sorted(i for p in plan for i in p["indices"])
        == np.flatnonzero(probability).tolist()
    )


def test_dense_stock_keeps_four_five_cookie_packets():
    plan = select_variable_packets(np.ones(80), 20)
    check_plan(plan, 20)
    assert [p["count"] for p in plan] == [5] * 4


def test_column_boundary_does_not_become_a_two_cookie_packet():
    probability = np.zeros(80)
    probability[[19, 20]] = 1
    plan = select_variable_packets(probability, 2)
    check_plan(plan, 2)
    assert [p["count"] for p in plan] == [1, 1]


def test_minimizes_grasps_before_confidence_and_prefers_supported_window():
    probability = np.zeros(80)
    probability[20:25] = 0.96
    probability[40:45] = 0.98
    probability[[0, 2, 4, 6, 8]] = 1
    plan = select_variable_packets(probability, 5)
    assert len(plan) == 1 and plan[0]["indices"] == list(range(40, 45))


def test_insufficient_supported_stock_returns_no_partial_goal():
    probability = np.zeros(80)
    probability[:4] = 1
    assert select_variable_packets(probability, 5) == []


@pytest.mark.parametrize("bad", [np.full(80, np.nan), np.ones(79), np.full(80, 1.1)])
def test_invalid_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        select_variable_packets(bad, 10)
