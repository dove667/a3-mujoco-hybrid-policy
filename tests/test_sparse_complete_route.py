"""Route only confident incomplete source layouts through existing explicit packet control."""

from types import SimpleNamespace

import numpy as np
import pytest
from combined_public_fill_policy import CombinedPublicFillDiagnostic
from sparse_complete_plan import choose_sparse_complete_plan
from sparse_complete_policy import SparseCompleteDiagnostic


def control():
    slots = np.array([[x, y, 0] for x in [-.028, .028]
                      for y in np.linspace(-.0126667, .0126667, 5)])
    return SimpleNamespace(slots=slots, geometry=SimpleNamespace(target_floor_z_m=.75),
                           half_size=np.array([.025, .0031667, .0125]))


def scene():
    return {"instance_count": 1, "count_probability": .999, "instances": [{
        "desired_count_prediction": 10, "desired_count_probability": .999,
        "occupied_slot_probabilities": [.001] * 20}]}


def presence():
    result = np.full(80, .001)
    result[:20] = .999
    result[60:] = .999
    return result


def test_incomplete_source_with_full_five_packets_is_admitted():
    ops, reason = choose_sparse_complete_plan(control(), presence(), scene())
    assert reason == "confident_sparse_complete_source_route"
    assert [op["count"] for op in ops] == [5, 5]
    assert len({i for op in ops for i in op["source"]["indices"]}) == 10


def test_full_source_keeps_current_standard_route():
    assert choose_sparse_complete_plan(control(), np.full(80, .999), scene())[0] is None


@pytest.mark.parametrize("change", ["dual", "nonempty", "uncertain", "wrong_capacity"])
def test_unresolved_or_different_target_keeps_parent_route(change):
    prediction = scene()
    if change == "dual":
        prediction["instance_count"] = 2
    elif change == "nonempty":
        prediction["instances"][0]["occupied_slot_probabilities"][0] = .99
    elif change == "uncertain":
        prediction["count_probability"] = .8
    else:
        prediction["instances"][0]["desired_count_prediction"] = 20
    assert choose_sparse_complete_plan(control(), presence(), prediction)[0] is None


def test_nested_bootstrap_restores_parent_alias_after_failure(monkeypatch):
    import whole_packet_policy as whole
    original = whole.choose_whole_operations
    def fail(actor, observation):
        assert whole.choose_whole_operations is not original
        raise RuntimeError("bootstrap failed")
    monkeypatch.setattr(CombinedPublicFillDiagnostic, "start", fail)
    actor = object.__new__(SparseCompleteDiagnostic)
    with pytest.raises(RuntimeError, match="bootstrap failed"):
        actor.start({})
    assert whole.choose_whole_operations is original
