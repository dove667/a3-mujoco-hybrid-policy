"""Confidence variants change eligibility while preserving independent helpers."""

import pytest
from neural_confidence_gates import set_confidence_gate
from test_neural_source_geometry import setup


@pytest.mark.parametrize(
    "presence,upright,p_limit,u_limit,expected",
    [
        (0.99, 0.87, 0.95, 0.98, False),
        (0.99, 0.87, 0.95, 0.85, True),
        (0.93, 0.87, 0.95, 0.85, False),
        (0.93, 0.87, 0.90, 0.85, True),
    ],
)
def test_real_takeover_eligibility_matches_gate_ablation(
    presence, upright, p_limit, u_limit, expected
):
    control, helper, observation, scene, events, _, _ = setup()
    helper.presence[44] = presence
    helper.upright[44] = upright
    set_confidence_gate(helper, p_limit, u_limit, events.append)
    action = control.act(observation, scene)
    assert (action is control.servo_action) == expected
    assert events[0]["event"] == "configure_public_neural_source_confidence_gate"
    assert events[0]["presence_threshold"] == p_limit
    assert events[0]["upright_threshold"] == u_limit


def test_one_variant_does_not_change_other_helpers():
    _, changed, _, _, _, _, _ = setup()
    _, baseline, _, _, _, _, _ = setup()
    set_confidence_gate(changed, 0.90, 0.85, lambda event: None)
    assert baseline.presence_threshold == 0.95
    assert baseline.upright_threshold == 0.98


@pytest.mark.parametrize(
    "presence,upright", [(0, 0.85), (0.9, 1.1), (float("nan"), 0.85)]
)
def test_invalid_configuration_does_not_partially_change_helper(presence, upright):
    _, helper, _, _, _, _, _ = setup()
    with pytest.raises(ValueError):
        set_confidence_gate(helper, presence, upright, lambda event: None)
    assert helper.presence_threshold == 0.95 and helper.upright_threshold == 0.98
