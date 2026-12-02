"""Only select variable-packet fallback from public visual evidence."""

import importlib

import numpy as np
import pytest
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root


def inputs():
    controller = importlib.import_module(
        "v10_leaves_17e0363838a9.two5_source1.legacy.rule_controller"
    ).RuleController(load_config(resource_root() / "configs/cookie_batch.yaml"))
    probability = np.zeros(80)
    probability[:20:2] = 1
    prediction = {
        "instance_count": 1,
        "count_probability": 1,
        "instances": [
            {
                "desired_count_prediction": 10,
                "desired_count_probability": 1,
                "occupied_slot_probabilities": [0.0] * 20,
            }
        ],
    }
    return controller, probability, prediction


def choose(control, probability, prediction):
    from variable_fill_gate import choose_variable_operations

    return choose_variable_operations(control, probability, prediction)


def test_sparse_empty_target_requests_all_ten_observed_slots():
    control, probability, prediction = inputs()
    operations, reason = choose(control, probability, prediction)
    assert reason == "complete_variable_plan"
    assert len(operations) == 10
    assert all(op["count"] == 1 for op in operations)
    assert sum(op["count"] for op in operations) == 10


def test_existing_complete_five_cookie_plan_keeps_current_controller():
    control, _, prediction = inputs()
    operations, reason = choose(control, np.ones(80), prediction)
    assert operations is None
    assert reason == "complete_fixed_packet_plan_available"


@pytest.mark.parametrize("occupancy", [0.5, 1.0])
def test_prefill_or_unknown_target_uses_existing_system(occupancy):
    control, probability, prediction = inputs()
    prediction["instances"][0]["occupied_slot_probabilities"][0] = occupancy
    operations, reason = choose(control, probability, prediction)
    assert operations is None
    assert reason == "target_not_confidently_empty"


def test_multiple_targets_use_existing_router():
    control, probability, prediction = inputs()
    prediction["instance_count"] = 2
    operations, _ = choose(control, probability, prediction)
    assert operations is None


def test_capacity_disagreement_uses_existing_system():
    control, probability, prediction = inputs()
    prediction["instances"][0]["desired_count_prediction"] = 20
    operations, _ = choose(control, probability, prediction)
    assert operations is None


def test_insufficient_confirmed_source_does_not_claim_complete():
    control, probability, prediction = inputs()
    probability[0] = 0
    operations, reason = choose(control, probability, prediction)
    assert operations is None
    assert reason == "no_complete_variable_plan"
