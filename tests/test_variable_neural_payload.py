"""Keep public grip admission and nominal CAD bounds when enabling the payload model."""

from types import SimpleNamespace

import numpy as np
import pytest
from reference_neural_held_pose import PublicGraspReference
from variable_neural_payload import NominalNeuralPayload


def setup(count):
    control = SimpleNamespace(
        count=count, _repairing=False, current_report={"grasp_verified": True, "measured_gripper_opening": 0.2},
        _stable_force=0.25, batch_index=0, total_steps=20, stage="TRANSPORT",
        half_size=np.array([0.025, 0.0031666667, 0.0185]),
    )
    model = NominalNeuralPayload.__new__(NominalNeuralPayload)
    model.actor = SimpleNamespace(controller=control)
    model.reference = PublicGraspReference()
    model.reference.eef = np.array([0, 0, 0.8, 1, 0, 0, 0])
    model.key = model.anchor = model.last_logged_measurement = None
    model.emit = lambda event: None
    model.predict = lambda observation: (np.array([0.001, 0.002, 0.003]), np.eye(3))
    observation = {"observation.force": np.r_[np.zeros(12), [1, 1], np.zeros(4)],
                   "observation.state": np.r_[np.zeros(7), 0.2, np.zeros(8)]}
    scene = {"held": {"count": count, "count_confidence": 0.9, "pose_confidence": 0.9,
                      "width_m": count * 0.0063333334, "center_tool": np.zeros(3),
                      "rotation_tool": np.eye(3), "measurement_id": "public20"}}
    return model, observation, scene


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_all_counts_use_same_public_gate_and_current_nominal_cookie_height(count):
    model, observation, scene = setup(count)
    result = model.estimate_scene(scene, observation, {"stage": "TRANSPORT"})
    held = result["held"]
    np.testing.assert_allclose(held["bounds_tool"][:, 1] - held["bounds_tool"][:, 0],
                               [0.05, count * 0.0063333334, 0.037])
    assert held["count"] == count
    assert held["geometry_method"] == "public_grasp_reference_v1"
    assert "nominal_cookie_cad" in held


@pytest.mark.parametrize("failure", ["weak_force", "wrong_count", "unverified_grasp", "missing_reference"])
def test_original_gate_rejects_without_overriding_geometry(failure):
    model, observation, scene = setup(3)
    if failure == "weak_force":
        observation["observation.force"][12] = 0
    elif failure == "wrong_count":
        scene["held"]["count"] = 2
    elif failure == "unverified_grasp":
        model.actor.controller.current_report["grasp_verified"] = False
    else:
        model.reference.eef = None
    assert model.estimate_scene(scene, observation, {"stage": "TRANSPORT"}) is scene


def test_reference_is_captured_and_cleared_from_public_feedback(monkeypatch):
    from high_preinsert_target_ablation import UnrefinedHighPreinsertDiagnostic
    from variable_payload_policy import VariablePayloadDiagnostic

    policy = VariablePayloadDiagnostic.__new__(VariablePayloadDiagnostic)
    reference = PublicGraspReference()
    policy.variable_payload_reference = reference
    policy.inner = SimpleNamespace(controller=SimpleNamespace(stage="LIFT"))
    monkeypatch.setattr(UnrefinedHighPreinsertDiagnostic, "act",
                        lambda self, observation, task="": np.zeros(14))
    observation = {"observation.force": np.r_[np.zeros(12), [1, 1], np.zeros(4)],
                   "observation.eef_pose": np.r_[[0, 0, 0.8, 1, 0, 0, 0], np.zeros(7)]}
    policy.act(observation)
    np.testing.assert_array_equal(reference.eef, observation["observation.eef_pose"][:7])
    observation["observation.force"][12:14] = 0
    for _ in range(3):
        policy.act(observation)
    assert reference.eef is None


def test_close_restores_vision_before_parent_lifecycle(monkeypatch):
    from high_preinsert_target_ablation import UnrefinedHighPreinsertDiagnostic
    from variable_payload_policy import VariablePayloadDiagnostic

    calls = []
    original = lambda observation, request: "original"
    current = lambda observation, request: "neural"
    vision = SimpleNamespace(estimate=current)
    auxiliary = SimpleNamespace(vision=vision, estimate=current)

    def restore():
        vision.estimate = original
        calls.append("restore")

    auxiliary.restore = restore
    policy = VariablePayloadDiagnostic.__new__(VariablePayloadDiagnostic)
    policy.variable_payload = auxiliary

    def parent_close(self):
        assert vision.estimate is original
        calls.append("parent")

    monkeypatch.setattr(UnrefinedHighPreinsertDiagnostic, "close", parent_close)
    policy.close()
    assert calls == ["restore", "parent"]
    assert policy.variable_payload is None
    assert policy.variable_payload_reference is None


def test_unexpected_vision_owner_is_not_overwritten():
    from variable_payload_policy import VariablePayloadDiagnostic

    policy = VariablePayloadDiagnostic.__new__(VariablePayloadDiagnostic)
    policy.variable_payload = SimpleNamespace(
        vision=SimpleNamespace(estimate=object()), estimate=object(),
    )
    with pytest.raises(ValueError, match="Another component"):
        policy.restore_variable_payload()
