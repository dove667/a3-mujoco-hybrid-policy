"""A filled appearance must not overwrite the initially inferred rigid-box capacity."""

import copy

from public_rim_template import PublicRimTemplate
from test_public_rim_template import scene


def test_later_wrong_capacity_head_cannot_replace_initial_public_capacity():
    initial = scene()
    misleading = copy.deepcopy(initial)
    misleading["instances"][0].update(
        desired_count_prediction=10, desired_count_probability=.999,
        center_xy_m=[.079, .096])
    tracker = PublicRimTemplate(initial, refine=lambda *args: misleading)
    pose, reason = tracker.read(None, {})
    assert reason == "supported_current_rim"
    assert pose["center_xy_m"] == [.079, .096]
    assert tracker.scene["instances"][0]["desired_count_prediction"] == 20
    assert tracker.scene["instances"][0]["desired_count_probability"] == .999
    assert tracker.scene["instances"][0]["occupied_slot_probabilities"] == [.001] * 20
    assert initial["instances"][0]["center_xy_m"] == [.085, .095]
