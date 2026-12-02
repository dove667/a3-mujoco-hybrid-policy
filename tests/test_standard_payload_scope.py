"""Keep standard payload feedback separate from the existing variable branch."""

from types import SimpleNamespace

import pytest
from standard_payload_policy import StandardPayloadDiagnostic
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic


@pytest.mark.parametrize("variable,capacity,expected", [(False, 10, True), (True, 10, False), (False, 20, False)])
def test_only_standard_branch_installs_model(monkeypatch, variable, capacity, expected):
    import standard_payload_policy as module
    installed = []
    def parent_start(actor, observation):
        actor.variable_branch = variable
        leaf = SimpleNamespace(controller=SimpleNamespace(stage="LIFT"), vision=SimpleNamespace())
        actor.inner = SimpleNamespace(policy=SimpleNamespace(transfer=leaf))
        actor.events = [{"capacity": capacity}]
    class FakePayload:
        def __init__(self, actor, reference, checkpoint, emit):
            installed.append((actor, reference, checkpoint))
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "start", parent_start)
    monkeypatch.setattr(module, "NominalNeuralPayload", FakePayload)
    monkeypatch.setenv("A3_REFERENCE_HELD_WEIGHTS", "frozen.pt")
    actor = object.__new__(StandardPayloadDiagnostic)
    actor.emit_neural = lambda event: actor.events.append(event)
    actor.start({})
    assert bool(installed) == expected
    assert actor.events[-1]["enabled"] == expected
    assert (actor.standard_payload_reference is not None) == expected


def test_restore_runs_before_parent_close(monkeypatch):
    order = []
    helper = SimpleNamespace()
    helper.estimate = lambda observation, request: {}
    helper.vision = SimpleNamespace(estimate=helper.estimate)
    helper.restore = lambda: order.append("restore")
    actor = object.__new__(StandardPayloadDiagnostic)
    actor.standard_payload = helper
    actor.standard_payload_reference = object()
    monkeypatch.setattr(TargetInstanceFallbackDiagnostic, "close", lambda actor: order.append("parent"))
    actor.close()
    assert order == ["restore", "parent"]
    assert actor.standard_payload is None
    assert actor.standard_payload_reference is None
