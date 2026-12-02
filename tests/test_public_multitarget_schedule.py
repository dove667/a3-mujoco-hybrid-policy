"""Route only two confidently empty public target instances supported by geometry."""
import copy
import importlib

import pytest


def prediction():
    return {
        "instance_count": 2, "count_probability": .99,
        "instances": [{
            "center_xy_m": [.09, y], "yaw_rad_mod_pi": .1,
            "geometry_status": "pale_instance_refined",
            "contour_rectangle_area_fraction": .95, "center_change_m": .004,
            "desired_count_prediction": 5, "desired_count_probability": .99,
            "occupied_slot_probabilities": [.0001] * 20,
        } for y in [.14, .04]],
    }


def select(value, capacity=10):
    return importlib.import_module("multitarget_schedule").select_schedule(
        value, capacity, minimum_separation_m=.07)


def test_two_empty_boxes_have_one_five_cookie_batch_each():
    value = prediction()
    original = copy.deepcopy(value)
    result = select(value)
    assert result["batch_target_indices"] == [0, 1]
    assert result["planned_counts"] == [5, 5]
    assert value == original


@pytest.mark.parametrize("failure", ["one_box", "weak_count", "missing_geometry",
                                    "large_shift", "occupied", "wrong_quota", "near_duplicate"])
def test_unreliable_or_unsupported_public_proposal_bypassed(failure):
    value = prediction()
    if failure == "one_box":
        value["instance_count"] = 1
        value["instances"].pop()
    elif failure == "weak_count":
        value["count_probability"] = .8
    elif failure == "missing_geometry":
        value["instances"][0]["geometry_status"] = "no_supported_region_keep_model"
    elif failure == "large_shift":
        value["instances"][0]["center_change_m"] = .03
    elif failure == "occupied":
        value["instances"][0]["occupied_slot_probabilities"][0] = .9
    elif failure == "wrong_quota":
        value["instances"][0]["desired_count_prediction"] = 20
    else:
        value["instances"][1]["center_xy_m"] = [.091, .139]
    assert select(value) is None


def test_public_large_capacity_is_not_reinterpreted_as_small():
    assert select(prediction(), capacity=20) is None


def test_external_labels_do_not_change_public_schedule():
    value = prediction()
    expected = select(value)
    value["task_id"] = "arbitrary-other-task"
    value["seed"] = 12345
    assert select(value) == expected
