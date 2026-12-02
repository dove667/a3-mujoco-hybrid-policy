"""Capture exact sensor pixels while excluding nonpublic observation extras."""
import hashlib
import json

import cv2
import numpy as np

from initial_rgb_capture import save_public_initial_rgb


def observation():
    return {
        **{"observation.images." + camera: np.arange(8*8*3, dtype=np.uint8).reshape(8,8,3)
           for camera in ("front", "left_wrist", "right_wrist")},
        "observation.state": np.zeros(16), "observation.eef_pose": np.zeros(14),
        "observation.force": np.zeros(18), "not_a_public_sensor": {"object_truth": "excluded"},
    }


def test_png_pixels_round_trip_exactly(tmp_path):
    public = observation()
    record = save_public_initial_rgb(public, tmp_path)
    for camera, item in record["images"].items():
        restored = cv2.cvtColor(cv2.imread(str(tmp_path/item["path"])), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(restored, public["observation.images."+camera])
        assert hashlib.sha256(restored.tobytes()).hexdigest() == item["rgb_pixel_sha256"]


def test_capture_metadata_contains_only_named_public_inputs(tmp_path):
    save_public_initial_rgb(observation(), tmp_path)
    record = json.loads((tmp_path/"initial-public-rgb.json").read_text())
    assert set(record) == {"instruction","images","observation.state",
                           "observation.eef_pose","observation.force"}
