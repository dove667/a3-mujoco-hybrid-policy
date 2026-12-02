"""Exercise variable packet geometry and fresh-scene admission on real controllers."""

import importlib

import numpy as np
import pytest
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from variable_neural_geometry import VariableNeuralSourceGeometry, packet_indices

PITCH = 0.0088333333333333


@pytest.fixture(params=("two5_inner", "two5_source1.legacy"))
def control(request):
    module = importlib.import_module(
        "v10_leaves_17e0363838a9." + request.param + ".rule_controller"
    )
    c = module.RuleController(
        load_config(resource_root() / "configs/cookie_batch.yaml")
    )
    c.stage = "LOCAL_ALIGN"
    c._alignment_attempt_views = 2
    c.current_report = {}
    c.source_column = 2
    c.set_budget(6000)
    return c


def setup_packet(control, count):
    control.batch_sizes = [count, count]
    control.ledger["planned_indices"] = list(range(20, 20 + count))
    control._selected_center = np.array(
        [0.1283333333, 0.25 + ((count - 1) / 2 - 2) * PITCH, 0.7685]
    )


def observation(pads=(0, 0), high=False):
    return {
        "observation.eef_pose": np.r_[
            [0.05, 0.05, 0.90] if high else [0.128, 0.27, 0.85],
            1,
            0,
            0,
            0,
            0.1,
            -0.25,
            0.92,
            1,
            0,
            0,
            0,
        ],
        "observation.force": np.r_[np.zeros(12), pads, np.zeros(4)],
        "observation.state": np.r_[np.zeros(7), 1.0, np.zeros(7), 1.0],
    }


def helper(control):
    return VariableNeuralSourceGeometry(
        control,
        [0.074, 0.25, 0.237, 0.25],
        np.ones(80),
        np.ones(80),
        lambda event: None,
    )


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_actual_span_and_window_follow_packet_quantity(control, count):
    setup_packet(control, count)
    h = helper(control)
    scene = {"group": {"confidence": 0.1}, "local_align": {"state": "unknown"}}
    chosen = h.eligible(observation(), scene)
    assert chosen is not None and len(chosen[0]) == count
    action = h.local_align(observation(), scene)
    assert action.shape == (14,) and np.isfinite(action).all()
    span = (count - 1) * PITCH + 2 * control.half_size[1]
    expected = (span + 0.0015 - 0.0053616) / 0.085
    assert control.opening == pytest.approx(expected)
    assert control._selected_center[1] == pytest.approx(
        0.25 + ((count - 1) / 2 - 2) * PITCH
    )
    assert not control.current_report["alignment_verified"]
    h.restore()


def test_preserves_confident_current_alignment(control):
    setup_packet(control, 2)
    h = helper(control)
    assert (
        h.eligible(
            observation(),
            {
                "group": {"confidence": 0.1},
                "local_align": {"state": "correct", "confidence": 0.8, "valid": False},
            },
        )
        is None
    )
    h.restore()


def test_posture_uncertainty_does_not_become_missing_source(control):
    setup_packet(control, 2)
    h = helper(control)
    h.upright[20] = 0.5
    assert h.eligible(observation(), {"group": {"confidence": 0.1}}) is None
    assert h.presence[20] == 1
    h.restore()


def test_rejects_cross_column_packet(control):
    setup_packet(control, 2)
    control.ledger["planned_indices"] = [39, 40]
    assert packet_indices(control) is None


def test_new_batch_can_refresh_same_column_only_from_clear_high_view(control):
    setup_packet(control, 2)
    h = helper(control)
    h.blocked_columns.add(2)
    h.used_columns.add(2)
    assert not h.refresh(observation(high=True), h.endpoints, h.presence, h.upright)
    control.batch_index = 1
    control.ledger["planned_indices"] = [26, 27]
    control.stage = "SELECT"
    assert not h.refresh(
        observation(pads=(0.5, 0), high=True), h.endpoints, h.presence, h.upright
    )
    assert 2 in h.blocked_columns
    assert h.refresh(observation(high=True), h.endpoints, h.presence, h.upright)
    assert 2 not in h.blocked_columns and 2 not in h.used_columns
    assert h.last_prediction_batch == 1
    h.restore()


def test_later_batch_requires_fresh_source_scores(control):
    setup_packet(control, 2)
    h = helper(control)
    control.batch_index = 1
    control.ledger["planned_indices"] = [40, 41]
    control._selected_center = np.array(
        [0.074 + 0.163 * 2 / 3, 0.25 - 1.5 * PITCH, 0.7685]
    )
    assert h.eligible(observation(), {"group": {"confidence": 0.1}}) is None
    h.restore()
