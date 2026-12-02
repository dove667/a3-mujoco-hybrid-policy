"""Exercise object-attached tracking with moving backgrounds and payload loss."""

import numpy as np
from wrist_payload_tracking import WristPayloadTracker


def image(dx=0, dy=0, background_shift=0, payload=True):
    rng = np.random.default_rng(17)
    background = rng.integers(20, 100, (256, 256, 3), dtype=np.uint8)
    rgb = np.roll(background, background_shift, axis=1)
    mask = np.zeros((256, 256), np.uint8)
    if payload:
        texture = rng.integers(0, 40, (64, 28), dtype=np.uint8)
        patch = np.stack((200 + texture, 145 + texture, 20 + texture), axis=-1)
        rgb[110 + dy:174 + dy, 112 + dx:140 + dx] = patch
        mask[110 + dy:174 + dy, 112 + dx:140 + dx] = 255
    return rgb, mask


def test_stable_payload_ignores_background_motion():
    reference, mask = image()
    tracker = WristPayloadTracker(reference, mask)
    for shift in [10, 20, 30]:
        actual, _ = image(background_shift=shift)
        result = tracker.update(actual)
        assert result["status"] == "stable"
        assert result["median_displacement_px"] < 0.5


def test_payload_translation_is_moved():
    reference, mask = image()
    tracker = WristPayloadTracker(reference, mask)
    for shift in [2, 4, 6, 8]:
        actual, _ = image(dx=shift, background_shift=10)
        result = tracker.update(actual)
    assert result["status"] == "moved"
    assert result["median_displacement_px"] > 6


def test_empty_reference_has_no_rigidity_claim():
    reference, mask = image(payload=False)
    tracker = WristPayloadTracker(reference, mask)
    assert tracker.update(reference)["status"] == "unresolved"


def test_disappearing_payload_does_not_claim_stable():
    reference, mask = image()
    tracker = WristPayloadTracker(reference, mask)
    actual, _ = image(payload=False, background_shift=20)
    assert tracker.update(actual)["status"] != "stable"
