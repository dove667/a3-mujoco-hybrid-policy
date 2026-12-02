"""Guard an experimental public target pose without changing normal or multi-box plans."""
import copy

import numpy as np
import pytest

from public_target_pose import apply_target_pose, select_target_pose


def scene(count=1, yaw=.8):
    return {
        "instance_count": count, "count_probability": .999,
        "instances": [
            {"center_xy_m": [.01, .10], "yaw_rad_mod_pi": yaw,
             "geometry_status": "pale_instance_refined",
             "contour_rectangle_area_fraction": .95, "center_change_m": .009}
            for _ in range(count)
        ],
    }


def test_selects_confident_single_target_outside_original_pose_bounds():
    pose = select_target_pose(scene(), [.095, .10])
    assert pose["yaw"] == pytest.approx(.8)
    np.testing.assert_array_equal(pose["center_xy_m"], [.01, .10])


def test_normal_target_is_exact_passthrough():
    prediction = scene(yaw=.02)
    prediction["instances"][0]["center_xy_m"] = [.10, .10]
    assert select_target_pose(prediction, [.095, .10]) is None


def test_multiple_targets_are_not_silently_reduced_to_one():
    assert select_target_pose(scene(count=2), [.095, .10]) is None


def test_uncertain_or_unsupported_geometry_is_not_installed():
    prediction = scene()
    prediction["count_probability"] = .8
    assert select_target_pose(prediction, [.095, .10]) is None
    prediction = scene()
    prediction["instances"][0]["geometry_status"] = "no_supported_region_keep_model"
    assert select_target_pose(prediction, [.095, .10]) is None


def test_target_update_preserves_source_and_input_geometry():
    original = {
        "source_box": {"center": np.array([.2, .3, 0.]), "yaw": 0.},
        "target_box": {"center": np.array([.095, .1, .74975]), "yaw": 0.},
    }
    saved = copy.deepcopy(original)
    updated = apply_target_pose(original, select_target_pose(scene(), [.095, .10]))
    assert updated["source_box"] is original["source_box"]
    np.testing.assert_array_equal(original["target_box"]["center"], saved["target_box"]["center"])
    np.testing.assert_array_equal(updated["target_box"]["center"], [.01, .10, .74975])
    assert updated["target_box"]["yaw"] == pytest.approx(.8)
