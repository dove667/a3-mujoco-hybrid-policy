"""Keep posture calibration local to each actor and preserve unsupported branches."""

from types import SimpleNamespace

import pytest
from calibrated_source_policy import (
    CalibratedPostureDiagnostic,
    ConservativePostureDiagnostic,
    ContactValidatedPostureDiagnostic,
)
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic
from variable_neural_geometry import VariableNeuralSourceGeometry


@pytest.mark.parametrize("kind,expected", [
    (CalibratedPostureDiagnostic, .98), (ConservativePostureDiagnostic, .95),
    (ContactValidatedPostureDiagnostic, .70)])
def test_only_owned_helper_changes_before_first_action(monkeypatch, kind, expected):
    def parent_start(actor, observation):
        actor.variable_geometry_helper = SimpleNamespace(upright_threshold=.98, presence_threshold=.95)
        actor.events = [{"event": "initial_public_variable_conditional_posture",
                         "conditional_upright_threshold": .98}]
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start", parent_start)
    actor = object.__new__(kind)
    actor.emit_neural = actor.events.append if hasattr(actor, "events") else lambda event: actor.events.append(event)
    actor.start({})
    assert actor.variable_geometry_helper.upright_threshold == expected
    assert actor.variable_geometry_helper.presence_threshold == .95
    assert actor.events[0]["conditional_upright_threshold"] == expected
    assert actor.events[0]["inherited_conditional_upright_threshold"] == .98
    assert VariableNeuralSourceGeometry.upright_threshold == .98


def test_nonvariable_branch_has_no_helper_to_change(monkeypatch):
    def parent_start(actor, observation):
        actor.events = []
        actor.variable_geometry_helper = None
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start", parent_start)
    actor = object.__new__(ConservativePostureDiagnostic)
    actor.emit_neural = lambda event: actor.events.append(event)
    actor.start({})
    assert actor.events[-1]["enabled"] is False
