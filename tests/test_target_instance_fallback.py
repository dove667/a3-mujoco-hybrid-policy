"""Require strong public empty-instance predictions before target routing fallback."""

import copy

import numpy as np
import pytest
from public_target_instance_fallback import select_instance_fallback


def prediction():
    return {"instance_count": 2, "count_probability": .99, "instances": [
        {"center_xy_m": [.09, y], "yaw_rad_mod_pi": .02,
         "desired_count_prediction": 5, "desired_count_probability": .99,
         "occupied_slot_probabilities": [0.001] * 10 + [.99] * 10}
        for y in [.14, .04]]}


def test_confident_empty_instances_survive_a_missing_boundary_fit():
    value = prediction()
    original = copy.deepcopy(value)
    result = select_instance_fallback(value, 10, minimum_separation_m=.07)
    assert result["planned_counts"] == [5, 5]
    assert result["batch_target_indices"] == [0, 1]
    assert result["targets"][1]["center_xy_m"] == [.09, .04]
    assert value == original


@pytest.mark.parametrize("change", ["count", "probability", "occupied", "duplicate",
                                    "large", "nan", "confidence", "capacity"])
def test_unsupported_or_ambiguous_instances_are_rejected(change):
    value, capacity = prediction(), 10
    if change == "count":
        value["instance_count"] = 1
    elif change == "probability":
        value["count_probability"] = .8
    elif change == "occupied":
        value["instances"][0]["occupied_slot_probabilities"][0] = .9
    elif change == "duplicate":
        value["instances"][1]["center_xy_m"] = [.09, .141]
    elif change == "large":
        value["instances"][0]["desired_count_prediction"] = 20
    elif change == "nan":
        value["instances"][0]["center_xy_m"][0] = np.nan
    elif change == "confidence":
        value["instances"][0]["desired_count_probability"] = .5
    else:
        capacity = 20
    assert select_instance_fallback(value, capacity, minimum_separation_m=.07) is None


def test_task_seed_and_evaluator_quota_cannot_change_routing():
    value = prediction()
    expected = select_instance_fallback(value, 10, minimum_separation_m=.07)
    value.update(task_id="irrelevant", seed=123, box_quota=5)
    assert select_instance_fallback(value, 10, minimum_separation_m=.07) == expected
