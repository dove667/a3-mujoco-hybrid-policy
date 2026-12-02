"""Reserve whole source packets without cutting them at target-run boundaries."""

import pytest
from whole_packet_order import whole_packet_order


def groups(lengths, capacities, order):
    assert sorted(order) == list(range(len(lengths)))
    result, cursor = [], 0
    for capacity in capacities:
        used, packets = 0, []
        while used < capacity:
            index = order[cursor]
            cursor += 1
            packets.append(index)
            used += lengths[index]
        assert used == capacity
        result.append(packets)
    assert cursor == len(order)
    return result


def test_sparse_small_avoids_splitting_four_into_three_and_one():
    lengths = [2, 4, 3, 1]
    order = whole_packet_order(lengths, [5, 5])
    assigned = groups(lengths, [5, 5], order)
    assert sorted(sorted(lengths[i] for i in run) for run in assigned) == [
        [1, 4],
        [2, 3],
    ]


def test_sparse_large_needs_six_whole_packets_not_seven_split_operations():
    lengths = [4, 5, 3, 5, 1, 2]
    order = whole_packet_order(lengths, [10, 10])
    groups(lengths, [10, 10], order)
    assert len(order) == 6


def test_keeps_existing_order_if_it_already_fits():
    assert whole_packet_order([2, 3, 5], [5, 5]) == [0, 1, 2]


def test_impossible_whole_assignment_is_explicit():
    assert whole_packet_order([3, 3], [2, 4]) is None


def test_multiple_boxes_and_fragmented_runs_conserve_every_packet():
    lengths, capacities = [1, 4, 2, 3, 5, 5], [5, 2, 3, 5, 5]
    original = lengths.copy()
    a = whole_packet_order(lengths, capacities)
    groups(lengths, capacities, a)
    assert whole_packet_order(lengths, capacities) == a
    assert lengths == original


@pytest.mark.parametrize(
    "lengths,capacities",
    [([0], [0]), ([6], [6]), ([True], [1]), ([2], [1]), ([], []), ([1.5], [1.5])],
)
def test_invalid_inventory_is_rejected(lengths, capacities):
    with pytest.raises(ValueError):
        whole_packet_order(lengths, capacities)
