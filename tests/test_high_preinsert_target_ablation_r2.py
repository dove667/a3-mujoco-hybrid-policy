"""Exercise the complete target/source/high-clearance installation order."""

from types import SimpleNamespace

import pytest
import static_refined_policy
from high_preinsert_target_ablation import UnrefinedHighPreinsertDiagnostic
from test_large_source_view_bridge import setup
from whole_packet_policy import WholePacketDiagnostic


def test_real_install_chain_keeps_outer_source_bridge(monkeypatch):
    control, scene, observation = setup()
    original = control.act
    factory = static_refined_policy.TargetRefinementScope
    events = []
    policy = UnrefinedHighPreinsertDiagnostic.__new__(UnrefinedHighPreinsertDiagnostic)
    policy.emit_neural = events.append

    def parent_start(self, observation):
        self.variable_branch = True
        self.inner = SimpleNamespace(controller=control, vision=SimpleNamespace())

    monkeypatch.setattr(WholePacketDiagnostic, "start", parent_start)
    policy.start(observation)
    assert static_refined_policy.TargetRefinementScope is factory
    assert policy.target_refinement_scope is None
    assert control.act == policy.source_view_bridge.wrapper
    assert policy.source_view_bridge.original_act == original
    control.act(observation, scene)
    policy.restore_high_preinsert()
    policy.restore_source_view_bridge()
    policy.restore_target_refinement()
    assert control.act == original


def test_scope_factory_restored_after_startup_exception(monkeypatch):
    factory = static_refined_policy.TargetRefinementScope
    policy = UnrefinedHighPreinsertDiagnostic.__new__(UnrefinedHighPreinsertDiagnostic)

    def failed_start(self, observation):
        raise RuntimeError("startup fixture")

    monkeypatch.setattr(WholePacketDiagnostic, "start", failed_start)
    with pytest.raises(RuntimeError, match="startup fixture"):
        policy.start({})
    assert static_refined_policy.TargetRefinementScope is factory
