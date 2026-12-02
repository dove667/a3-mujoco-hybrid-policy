"""Constrain carrying translation while preserving unrelated servo paths."""

from types import SimpleNamespace

import pytest
from transport_step_cap import TransportStepCap


@pytest.mark.parametrize(
    "phase,requested,expected",
    [
        ("TRANSPORT", 0.015, 0.0075),
        ("TRANSPORT", 0.003, 0.003),
        ("PLACE", 0.015, 0.015),
        ("LIFT", 0.015, 0.015),
    ],
)
def test_only_fast_transport_is_capped(phase, requested, expected):
    control = SimpleNamespace(stage=phase, batch_index=2)
    control._servo = lambda obs, target, rotation, step: step
    events = []
    helper = TransportStepCap(control, events.append, enabled=True)
    assert control._servo(None, None, None, requested) == expected
    assert helper.changed_calls == int(expected != requested)
    helper.restore()
    assert control._servo(None, None, None, requested) == requested


def test_disabled_control_retains_original_translation():
    control = SimpleNamespace(stage="TRANSPORT", batch_index=0)
    control._servo = lambda obs, target, rotation, step: step
    helper = TransportStepCap(control, lambda e: None, enabled=False)
    assert control._servo(None, None, None, 0.015) == 0.015
    assert helper.changed_calls == 0


def test_logs_first_actual_cap_once_per_batch():
    control = SimpleNamespace(stage="TRANSPORT", batch_index=0)
    control._servo = lambda obs, target, rotation, step: step
    events = []
    helper = TransportStepCap(control, events.append, enabled=True)
    for _ in range(3):
        control._servo(None, None, None, 0.015)
    control.batch_index = 1
    control._servo(None, None, None, 0.015)
    assert helper.changed_calls == 4
    assert [e["batch"] for e in events] == [0, 1]


def test_real_controller_keeps_positional_tolerance_and_keyword_defaults():
    import numpy as np
    from a3_dual_arm_sim.config import load_config
    from a3_dual_arm_sim.paths import resource_root
    from v10_leaves_17e0363838a9.two10_inner.rule_controller import RuleController

    control = RuleController(load_config(resource_root() / "configs/cookie_batch.yaml"))
    control.stage = "LOCAL_ALIGN"
    observation = {
        "observation.eef_pose": np.r_[0.0, 0, 0, 1, 0, 0, 0],
        "observation.velocity": np.zeros(16),
        "observation.force": np.zeros(18),
    }
    helper = TransportStepCap(control, lambda event: None, enabled=True)
    _, strict_reached = control._servo(
        observation, [0.001, 0, 0], np.eye(3), 0.001, 0.0007
    )
    _, default_reached = control._servo(observation, [0.001, 0, 0], np.eye(3))
    _, keyword_reached = control._servo(
        observation, [0.001, 0, 0], np.eye(3), speed=0.001, tolerance=0.0007
    )
    assert not strict_reached and default_reached and not keyword_reached
    helper.restore()
