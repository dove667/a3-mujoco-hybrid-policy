"""Plan only visually empty target slots and preserve the existing bootstrap hooks."""

from types import SimpleNamespace

import numpy as np
import pytest
from nonempty_target_plan import plan_nonempty_target
from nonempty_target_policy_r2 import NonemptyTargetDiagnostic
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic


def control():
    slots = np.array([[x, y, 0] for x in [-.028, .028]
                      for y in np.linspace(-.0126667, .0126667, 5)])
    return SimpleNamespace(slots=slots, geometry=SimpleNamespace(target_floor_z_m=.75),
                           half_size=np.array([.025, .0031667, .0125]))


def scene(left_filled=True):
    occupied = [.99, .01] if left_filled else [.01, .99]
    return {"instance_count": 1, "count_probability": .999, "instances": [{
        "desired_count_prediction": 10, "desired_count_probability": .999,
        "occupied_slot_probabilities": occupied * 5 + [.01] * 10}]}


@pytest.mark.parametrize("left_filled,empty_column", [(True, 1), (False, 0)])
def test_complete_source_inventory_still_respects_nonempty_target(left_filled, empty_column):
    operations, initial, reason = plan_nonempty_target(
        control(), np.ones(80), scene(left_filled))
    assert reason == "confident_nonempty_target_remaining_slots"
    assert initial == 5
    assert sum(op["count"] for op in operations) == 5
    assert {op["target_column"] for op in operations} == {empty_column}


def test_uncertain_slot_keeps_parent_route():
    prediction = scene()
    prediction["instances"][0]["occupied_slot_probabilities"][2] = .5
    assert plan_nonempty_target(control(), np.ones(80), prediction)[0] is None


def test_empty_target_keeps_parent_route():
    prediction = scene()
    prediction["instances"][0]["occupied_slot_probabilities"] = [.01] * 20
    assert plan_nonempty_target(control(), np.ones(80), prediction)[0] is None


def test_bootstrap_aliases_restore_after_error(monkeypatch):
    import variable_fill_policy as variable
    import whole_packet_policy as whole
    choose, install = whole.choose_whole_operations, variable.install_packet_operations
    def fail_start(actor, observation):
        assert whole.choose_whole_operations is not choose
        assert variable.install_packet_operations is not install
        raise RuntimeError("test bootstrap interruption")
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start", fail_start)
    actor = object.__new__(NonemptyTargetDiagnostic)
    with pytest.raises(RuntimeError, match="test bootstrap"):
        actor.start({})
    assert whole.choose_whole_operations is choose
    assert variable.install_packet_operations is install


def test_bootstrap_passes_visual_initial_count_to_adapter(monkeypatch):
    import variable_fill_policy as variable
    captured = {}
    def fake_install(control, operations, **kwargs):
        captured.update(kwargs)
    def parent_start(actor, observation):
        actor.events = []
        import whole_packet_policy as whole
        operations, _ = whole.choose_whole_operations(control(), np.ones(80), scene())
        variable.install_packet_operations(control(), operations, max_steps=6000, emit=lambda row: None)
    monkeypatch.setattr(variable, "install_packet_operations", fake_install)
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start", parent_start)
    actor = object.__new__(NonemptyTargetDiagnostic)
    actor.emit_neural = lambda event: actor.events.append(event)
    actor.start({})
    assert captured["initial_occupied_count"] == 5
    assert captured["max_steps"] == 6000
    assert actor.events[-1]["enabled"] is True
    assert variable.install_packet_operations is fake_install


def test_real_whole_packet_bootstrap_keeps_nonempty_override(monkeypatch):
    import variable_fill_policy as variable
    import whole_packet_policy as whole
    from retained_grid_policy import RetainedGridDiagnostic
    previous_choose = variable.choose_variable_operations
    previous_whole = whole.choose_whole_operations
    captured = {}
    def fake_install(control, operations, **kwargs):
        captured.update(kwargs)
    def base_start(actor, observation):
        operations, _ = variable.choose_variable_operations(control(), np.ones(80), scene())
        variable.install_packet_operations(control(), operations, max_steps=6000, emit=lambda row: None)
    monkeypatch.setattr(variable, "install_packet_operations", fake_install)
    monkeypatch.setattr(RetainedGridDiagnostic, "start", base_start)
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start",
                        lambda actor, observation: whole.WholePacketDiagnostic.start(actor, observation))
    actor = object.__new__(NonemptyTargetDiagnostic)
    actor.events = []
    actor.emit_neural = lambda event: actor.events.append(event)
    actor.start({})
    assert captured["initial_occupied_count"] == 5
    assert actor.events[-1]["enabled"] is True
    assert variable.choose_variable_operations is previous_choose
    assert whole.choose_whole_operations is previous_whole
