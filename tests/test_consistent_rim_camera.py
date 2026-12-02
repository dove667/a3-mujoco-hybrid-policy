"""Keep legacy source projection intact and use the initial target camera frame."""

from types import SimpleNamespace

import numpy as np
from consistent_rim_camera import ConsistentRimRefresh


def test_only_rim_reader_uses_nominal_camera_and_original_fit_receives_legacy():
    nominal = {"pos": np.array([0., 0., 1.]), "rotation": np.eye(3), "fovy": 45.}
    adjusted = {"pos": np.array([.012, .004, 1.]), "rotation": np.eye(3), "fovy": 46.}
    received, read, camera_calls = [], [], []
    def original(observation, cameras):
        received.append(cameras)
        return {"target_box": {"center": np.array([.07, .1, .76]), "confidence": .7}}
    vision = SimpleNamespace(_fit_boxes=original)
    control = SimpleNamespace(stage="TRANSPORT", batch_index=0, total_steps=100)
    def public_camera(observation):
        camera_calls.append(observation)
        return nominal
    class Tracker:
        def read(self, image, camera):
            read.append(camera)
            return {"center_xy_m": [.08, .09], "yaw": 0., "confidence": .95,
                    "position_error_m": .006, "rim_area_fraction": .95}, "supported"
    refresh = ConsistentRimRefresh(vision, control, Tracker(), public_camera, lambda e: None)
    observation = {"observation.images.front": "rgb"}
    cameras = {"front": adjusted}
    result = vision._fit_boxes(observation, cameras)
    assert received == [cameras] and received[0]["front"] is adjusted
    assert camera_calls == [observation] and read[0] is nominal
    assert np.allclose(result["target_box"]["center"], [.08, .09, .76])
    assert np.array_equal(adjusted["pos"], [.012, .004, 1.])
    refresh.restore()
    assert vision._fit_boxes is original


def test_camera_provider_is_not_called_during_source_or_place():
    calls = []
    def original(*args):
        return {"target_box": {"center": np.zeros(3), "confidence": .8}}
    control = SimpleNamespace(stage="CLOSE", batch_index=0, total_steps=1)
    vision = SimpleNamespace(_fit_boxes=original)
    refresh = ConsistentRimRefresh(
        vision, control, None, lambda obs: calls.append(obs), lambda e: None)
    vision._fit_boxes({}, {})
    control.stage = "PLACE"
    vision._fit_boxes({}, {})
    assert calls == []
    refresh.restore()
