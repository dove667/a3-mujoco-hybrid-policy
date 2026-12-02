"""Keep public source-held geometry only under corroborating carry observations."""

import copy

import numpy as np
import pytest
from payload_reference_scope import PayloadReferenceScope
from test_wrist_payload_tracking import image


class Control:
    def __init__(self):
        self.stage = "LIFT"
        self.batch_index = 0
        self.total_steps = 0
        self.opening = 0.3
        self.received = None

    def _touch(self, observation):
        return observation["pads"]

    def act(self, observation, scene):
        self.received = copy.deepcopy(scene)
        self.total_steps += 1
        self.stage = observation.get("next_stage", self.stage)
        return np.zeros(14)


def observation(**kwargs):
    rgb, _ = image()
    return {"observation.images.left_wrist": rgb, "pads": [1.5, 1.5], **kwargs}


def scene(slip=0):
    return {"held": {
        "center_tool": [0, slip, -0.01],
        "rotation_tool": np.eye(3).tolist(), "width_m": 0.019,
        "count": 3, "count_confidence": 0.7, "pose_confidence": 0.9,
        "slip_m": slip, "measurement_id": "fresh",
    }}


def prepared():
    control = Control()
    events = []
    scope = PayloadReferenceScope(control, events.append)
    control.act(observation(next_stage="TRANSPORT"), scene())
    control.act(observation(), scene())
    return control, scope, events


def test_stable_carry_retains_source_geometry_without_mutating_input():
    control, scope, events = prepared()
    raw = scene(0.011)
    original = copy.deepcopy(raw)
    control.act(observation(), raw)
    assert raw == original
    assert control.received["held"]["slip_m"] == 0
    assert control.received["held"]["center_tool"] == [0, 0, -0.01]
    assert events[-1]["event"] == "retain_public_payload_reference"
    scope.restore()


@pytest.mark.parametrize("stage", ["PLACE", "OPEN", "SLIP_RECHECK"])
def test_no_override_outside_transport(stage):
    control, scope, _ = prepared()
    control.stage = stage
    control.act(observation(), scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    scope.restore()


@pytest.mark.parametrize("pads", [[0, 1.5], [1.5, 12], [0.2, 1.5]])
def test_bad_contact_does_not_override(pads):
    control, scope, _ = prepared()
    control.act(observation(pads=pads), scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    scope.restore()


def test_count_width_or_opening_change_does_not_override():
    for change in ["count", "width_m", "opening"]:
        control, scope, _ = prepared()
        raw = scene(0.011)
        if change == "count":
            raw["held"]["count"] = 2
        elif change == "width_m":
            raw["held"]["width_m"] = 0.023
        else:
            control.opening = 0.35
        control.act(observation(), raw)
        assert control.received["held"]["slip_m"] == 0.011
        scope.restore()


def test_changed_payload_or_new_batch_cannot_use_old_reference():
    control, scope, _ = prepared()
    rgb, _ = image(dx=8)
    control.act(observation(**{"observation.images.left_wrist": rgb}), scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    control.batch_index += 1
    control.act(observation(), scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    scope.restore()


def test_restore_checks_hook_ownership():
    control, scope, _ = prepared()
    control.act = lambda *args: None
    with pytest.raises(ValueError, match="replaced"):
        scope.restore()


def test_intervening_observation_phase_breaks_consecutive_evidence():
    control, scope, _ = prepared()
    control.stage = "PREPLACE_OBSERVE"
    control.act(observation(), scene())
    control.stage = "TRANSPORT"
    control.act(observation(), scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    scope.restore()


def test_missing_or_changed_camera_falls_back():
    control, scope, _ = prepared()
    obs = observation()
    obs.pop("observation.images.left_wrist")
    control.act(obs, scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    obs = observation(**{"observation.images.left_wrist": np.zeros((128, 128, 3), np.uint8)})
    control.act(obs, scene(0.011))
    assert control.received["held"]["slip_m"] == 0.011
    scope.restore()
