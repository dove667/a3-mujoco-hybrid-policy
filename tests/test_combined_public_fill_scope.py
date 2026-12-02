"""Protect dual targets and replace stale controller references before payload inference."""

from types import SimpleNamespace

import pytest
from combined_public_fill_policy import CombinedPublicFillDiagnostic
from single_target_payload_policy_r2 import SingleTargetPayloadDiagnostic
from standard_payload_policy import StandardPayloadDiagnostic


@pytest.mark.parametrize("instances,confidence,expected", [(1, .999, True), (2, .999, False), (1, .8, False)])
def test_only_confident_single_target_reaches_new_payload_binding(monkeypatch, instances, confidence, expected):
    calls = []
    monkeypatch.setattr(StandardPayloadDiagnostic, "bind_standard_payload", lambda actor: calls.append(True))
    actor = object.__new__(SingleTargetPayloadDiagnostic)
    actor.standard_payload_eligible = True
    actor.events = [{"event": "initial_public_target_scene", "refined": {
        "instance_count": instances, "count_probability": confidence}}]
    actor.bind_standard_payload()
    assert bool(calls) == expected
    assert actor.standard_payload_eligible == expected


def test_controller_replacement_rebinds_owned_payload(monkeypatch):
    calls = []
    monkeypatch.setattr(StandardPayloadDiagnostic, "bind_standard_payload", lambda actor: calls.append("bind"))
    actor = object.__new__(SingleTargetPayloadDiagnostic)
    actor.events = [{"event": "initial_public_target_scene", "refined": {
        "instance_count": 1, "count_probability": .999}}]
    actor.standard_payload = SimpleNamespace(actor=SimpleNamespace(controller=object()))
    actor.standard_payload_leaf = SimpleNamespace(controller=object())
    actor.restore_standard_payload = lambda: calls.append("restore")
    actor.bind_standard_payload()
    assert calls == ["restore", "bind"]


def test_combination_retains_calibrated_posture_and_nonempty_bootstrap():
    assert CombinedPublicFillDiagnostic.posture_threshold == .95
    assert CombinedPublicFillDiagnostic.start.__module__ == "nonempty_target_policy_r2"
    assert issubclass(CombinedPublicFillDiagnostic, SingleTargetPayloadDiagnostic)
