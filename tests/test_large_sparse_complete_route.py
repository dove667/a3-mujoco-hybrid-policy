"""Validate source/target conservation and preserve all parent route boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
from combined_public_fill_policy import CombinedPublicFillDiagnostic
from large_sparse_complete_plan import choose_large_sparse_complete_plan
from large_sparse_complete_policy import LargeSparseCompleteDiagnostic


def control(rows=10):
    return SimpleNamespace(
        slots=np.array([[x, y, 0] for x in [-.028, .028]
                        for y in np.linspace(-.03, .03, rows)]),
        geometry=SimpleNamespace(target_floor_z_m=.75),
        half_size=np.array([.025, .0031667, .0125]))


def scene(capacity=20):
    return {"instance_count": 1, "count_probability": .999, "instances": [{
        "desired_count_prediction": capacity, "desired_count_probability": .999,
        "occupied_slot_probabilities": [.001] * 20}]}


def presence():
    probabilities = np.full(80, .001)
    probabilities[:20] = probabilities[60:] = .999
    return probabilities


def test_four_packets_fill_twenty_distinct_slots():
    operations, reason = choose_large_sparse_complete_plan(control(), presence(), scene())
    assert reason == "confident_large_sparse_complete_source_route"
    assert [op["count"] for op in operations] == [5, 5, 5, 5]
    assert len({i for op in operations for i in op["source"]["indices"]}) == 20
    assert {(op["target_column"], r) for op in operations for r in op["target_rows"]} == {
        (c, r) for c in [0, 1] for r in range(10)}


@pytest.mark.parametrize("fault", ["dense", "small", "dual", "nonempty", "uncertain", "quota", "too_few"])
def test_other_routes_are_not_admitted(fault):
    ctl, probability, prediction = control(), presence(), scene()
    if fault == "dense":
        probability[:] = .999
    elif fault == "small":
        ctl, prediction = control(5), scene(10)
    elif fault == "dual":
        prediction["instance_count"] = 2
    elif fault == "nonempty":
        prediction["instances"][0]["occupied_slot_probabilities"][0] = .99
    elif fault == "uncertain":
        prediction["count_probability"] = .8
    elif fault == "quota":
        prediction["instances"][0]["desired_count_prediction"] = 10
    else:
        probability[:] = .001
        probability[:15] = .999
    assert choose_large_sparse_complete_plan(ctl, probability, prediction)[0] is None


@pytest.mark.parametrize("rows", [5, 10])
def test_nested_route_bootstrap_restores_alias_and_retains_small_route(monkeypatch, rows):
    import whole_packet_policy as whole
    original = whole.choose_whole_operations
    results = []
    def bootstrap(actor, observation):
        operations, reason = whole.choose_whole_operations(control(rows), presence(), scene(2 * rows))
        assert operations is not None
        results.append(reason)
    monkeypatch.setattr(CombinedPublicFillDiagnostic, "start", bootstrap)
    actor = object.__new__(LargeSparseCompleteDiagnostic)
    events = []
    actor.emit_neural = events.append
    actor.start({})
    assert whole.choose_whole_operations is original
    assert results == ["confident_sparse_complete_source_route" if rows == 5
                       else "confident_large_sparse_complete_source_route"]
    declaration = next(e for e in events if e["event"] == "declare_large_sparse_complete_source_route")
    assert declaration["enabled"] == (rows == 10)


def test_nested_bootstrap_restores_alias_on_exception(monkeypatch):
    import whole_packet_policy as whole
    original = whole.choose_whole_operations
    def fail(actor, observation):
        raise RuntimeError("failed")
    monkeypatch.setattr(CombinedPublicFillDiagnostic, "start", fail)
    actor = object.__new__(LargeSparseCompleteDiagnostic)
    with pytest.raises(RuntimeError, match="failed"):
        actor.start({})
    assert whole.choose_whole_operations is original
