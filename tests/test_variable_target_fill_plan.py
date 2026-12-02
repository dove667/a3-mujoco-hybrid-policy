"""Check source-to-target conservation for sparse and partially occupied boxes."""

import numpy as np
import pytest


def target(rows=5, occupied=()):
    occupancy = np.zeros((2, rows))
    for column, row in occupied:
        occupancy[column, row] = 1
    centers = np.zeros((2, rows, 3))
    centers[:, :, 0] = np.array([-0.03, 0.03])[:, None]
    centers[:, :, 1] = np.arange(rows) * 0.0065
    return {"occupancy": occupancy, "centers_local": centers}


def plan(source, targets):
    from variable_target_fill_plan import plan_fill_operations

    return plan_fill_operations(np.asarray(source, dtype=float), targets)


def verify(result, targets):
    source_ids, target_ids = [], []
    for op in result["operations"]:
        ids = op["source"]["indices"]
        rows = op["target_rows"]
        assert len(ids) == len(rows) == op["count"]
        assert 1 <= len(ids) <= 5
        assert ids == list(range(ids[0], ids[0] + len(ids)))
        assert ids[0] // 20 == ids[-1] // 20
        source_ids.extend(ids)
        for row in rows:
            assert (
                targets[op["target_index"]]["occupancy"][op["target_column"], row] == 0
            )
            target_ids.append((op["target_index"], op["target_column"], row))
        centers = targets[op["target_index"]]["centers_local"][
            op["target_column"], rows
        ]
        np.testing.assert_allclose(op["center_local"], centers.mean(axis=0))
    assert len(set(source_ids)) == len(source_ids)
    assert len(set(target_ids)) == len(target_ids)
    assert len(target_ids) == result["known_empty_slots"]
    return source_ids


def test_sparse_singletons_fill_both_columns_without_batch_index_mapping():
    source = np.zeros(80)
    source[np.arange(0, 20, 2)] = 1
    targets = [target()]
    result = plan(source, targets)
    assert result["status"] == "ready"
    assert len(result["operations"]) == 10
    assert set(verify(result, targets)) == set(np.arange(0, 20, 2))


def test_mixed_source_lengths_and_prefill_do_not_cross_occupied_target():
    source = np.zeros(80)
    source[20:29] = 1
    targets = [target(occupied=((0, 2),))]
    result = plan(source, targets)
    assert result["status"] == "ready"
    assert result["known_empty_slots"] == 9
    verify(result, targets)


def test_two_targets_share_inventory_without_reusing_cookies():
    targets = [target(), target()]
    result = plan(np.ones(80), targets)
    assert result["known_empty_slots"] == 20
    assert {op["target_index"] for op in result["operations"]} == {0, 1}
    verify(result, targets)


def test_unknown_target_slot_is_not_treated_as_empty_or_full():
    item = target(occupied=((c, r) for c in range(2) for r in range(5)))
    item["occupancy"][0, 2] = 0.5
    result = plan(np.ones(80), [item])
    assert result["status"] == "needs_target_observation"
    assert result["unknown_target_slots"] == 1
    assert not result["observed_full"]
    assert result["operations"] == []


def test_all_occupied_is_distinct_from_source_shortage():
    full = target(occupied=((c, r) for c in range(2) for r in range(5)))
    result = plan(np.zeros(80), [full])
    assert result["status"] == "observed_full"
    assert result["observed_full"]
    shortage = plan(np.zeros(80), [target()])
    assert shortage["status"] == "insufficient_source"
    assert not shortage["observed_full"]
    assert shortage["operations"] == []


def test_large_target_has_exact_twenty_destination_slots():
    targets = [target(rows=10)]
    result = plan(np.ones(80), targets)
    assert result["known_empty_slots"] == 20
    assert len(result["operations"]) == 4
    verify(result, targets)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_bad_target_probabilities_are_rejected(bad):
    item = target()
    item["occupancy"][0, 0] = bad
    with pytest.raises(ValueError):
        plan(np.ones(80), [item])
