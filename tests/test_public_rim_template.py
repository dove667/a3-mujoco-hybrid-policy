"""Test public rigid-rim tracking without dynamic capacity reclassification."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from public_rim_template import PublicRimTemplate
from rim_transport_refresh import RimTransportRefresh


def scene():
    return {"instance_count": 1, "count_probability": .999, "plane_z_m": .767,
            "instances": [{
                "center_xy_m": [.085, .095], "yaw_rad_mod_pi": .02,
                "desired_count_prediction": 20, "desired_count_probability": .999,
                "occupied_slot_probabilities": [.001] * 20,
                "geometry_status": "pale_instance_refined",
                "contour_rectangle_area_fraction": .95, "center_change_m": .005,
                "short_side_m": .13, "long_side_m": .16,
            }]}


@pytest.mark.parametrize("fault", ["dual", "small", "nonempty", "unknown", "shape", "nan"])
def test_invalid_initial_template_is_rejected(fault):
    value = scene()
    target = value["instances"][0]
    if fault == "dual":
        value["instance_count"] = 2
    elif fault == "small":
        target["desired_count_prediction"] = 10
    elif fault == "nonempty":
        target["occupied_slot_probabilities"][0] = .99
    elif fault == "unknown":
        target["occupied_slot_probabilities"][0] = .5
    elif fault == "shape":
        target["short_side_m"] = 0
    else:
        value["count_probability"] = float("nan")
    with pytest.raises(ValueError):
        PublicRimTemplate(value)


def test_tracking_updates_public_search_anchor_and_keeps_initial_capacity():
    proposals, inputs = [scene(), scene()], []
    proposals[0]["instances"][0]["center_xy_m"] = [.079, .096]
    proposals[1]["instances"][0]["center_xy_m"] = [.078, .097]
    def refine(image, camera, coarse, plane):
        inputs.append(copy.deepcopy(coarse))
        return proposals[len(inputs) - 1]
    tracker = PublicRimTemplate(scene(), refine=refine)
    assert tracker.read(None, {})[0]["center_xy_m"] == [.079, .096]
    assert tracker.read(None, {})[0]["center_xy_m"] == [.078, .097]
    assert inputs[1]["instances"][0]["center_xy_m"] == [.079, .096]
    assert inputs[1]["instances"][0]["desired_count_prediction"] == 20


@pytest.mark.parametrize("fault", ["shrunk", "jump", "yaw", "partial", "unsupported"])
def test_unreliable_current_rim_does_not_move_search_anchor(fault):
    candidate = scene()
    target = candidate["instances"][0]
    if fault == "shrunk":
        target["short_side_m"] = .08
    elif fault == "jump":
        target["center_xy_m"][0] += .021
    elif fault == "yaw":
        target["yaw_rad_mod_pi"] += np.deg2rad(16)
    elif fault == "partial":
        target["contour_rectangle_area_fraction"] = .79
    else:
        target["geometry_status"] = "no_supported_region_keep_model"
    tracker = PublicRimTemplate(scene(), refine=lambda *args: candidate)
    assert tracker.read(None, {})[0] is None
    assert tracker.scene["instances"][0]["center_xy_m"] == [.085, .095]


def fixture():
    source = {"center": np.array([.1, .3, .7])}
    def original(observation, cameras):
        return {"source_box": source, "target_box": {
            "center": np.array([.07, .1, .76]), "confidence": .7}}
    vision = SimpleNamespace(_fit_boxes=original)
    control = SimpleNamespace(batch_index=0, total_steps=100, stage="TRANSPORT")
    values = [scene()]
    tracker = PublicRimTemplate(scene(), refine=lambda *args: values[-1])
    events = []
    refresh = RimTransportRefresh(vision, control, tracker, events.append)
    return refresh, vision, control, values, events, source, original


def test_refresh_preserves_source_and_z_and_marks_fresh_supported_rim():
    refresh, vision, _, _, _, source, _ = fixture()
    result = vision._fit_boxes({"observation.images.front": None}, {"front": {}})
    assert result["source_box"] is source
    assert np.allclose(result["target_box"]["center"], [.085, .095, .76])
    assert result["target_box"]["anchor_confirmed"]
    assert result["target_box"]["position_source"] == "current public rigid-rim template"
    refresh.restore()


def test_cache_expires_and_cannot_carry_a_fresh_pose_across_batches():
    refresh, vision, control, values, _, _, _ = fixture()
    observation, cameras = {"observation.images.front": None}, {"front": {}}
    vision._fit_boxes(observation, cameras)
    rejected = scene()
    rejected["instances"][0]["geometry_status"] = "no_supported_region_keep_model"
    values.append(rejected)
    control.total_steps = 125
    assert np.allclose(vision._fit_boxes(observation, cameras)["target_box"]["center"][:2], [.085, .095])
    control.total_steps = 131
    assert np.allclose(vision._fit_boxes(observation, cameras)["target_box"]["center"][:2], [.07, .1])
    control.batch_index = 1
    control.total_steps = 132
    assert np.allclose(vision._fit_boxes(observation, cameras)["target_box"]["center"][:2], [.07, .1])
    refresh.restore()


def test_place_and_source_phases_do_not_refresh_or_override():
    refresh, vision, control, _, events, _, _ = fixture()
    for stage in ["CLOSE", "SOURCE_OBSERVE", "PLACE", "OPEN"]:
        control.stage = stage
        assert np.allclose(vision._fit_boxes({}, {})["target_box"]["center"][:2], [.07, .1])
    assert events == []
    refresh.restore()


def test_restore_owns_exact_hook_and_is_idempotent():
    refresh, vision, _, _, _, _, original = fixture()
    refresh.restore()
    assert vision._fit_boxes is original
    refresh.restore()
    refresh, vision, *_ = fixture()
    vision._fit_boxes = lambda *args: None
    with pytest.raises(ValueError, match="Another component"):
        refresh.restore()
