"""Check masked payload appearance without matching surrounding scenery."""

import numpy as np
from payload_appearance_reference import PayloadAppearanceReference
from test_wrist_payload_tracking import image


def test_background_changes_do_not_change_reference_appearance():
    rgb, mask = image()
    reference = PayloadAppearanceReference(rgb, mask)
    current, _ = image(background_shift=30)
    result = reference.compare(current)
    assert result["correlation"] > 0.999


def test_translated_payload_does_not_match_fixed_reference():
    rgb, mask = image()
    reference = PayloadAppearanceReference(rgb, mask)
    current, _ = image(dx=8)
    assert reference.compare(current)["correlation"] < 0.7


def test_missing_payload_does_not_match_fixed_reference():
    rgb, mask = image()
    reference = PayloadAppearanceReference(rgb, mask)
    current, _ = image(payload=False)
    assert reference.compare(current)["correlation"] < 0.7


def test_empty_mask_is_unresolved():
    rgb, mask = image(payload=False)
    assert PayloadAppearanceReference(rgb, mask).compare(rgb)["correlation"] is None


def test_flat_reference_is_unresolved():
    rgb, mask = image()
    rgb[mask.astype(bool)] = [220, 160, 40]
    assert PayloadAppearanceReference(rgb, mask).compare(rgb)["correlation"] is None


def test_additive_lighting_preserves_correlation():
    rgb, mask = image()
    reference = PayloadAppearanceReference(rgb, mask)
    current = np.clip(rgb.astype(int) + 10, 0, 255).astype(np.uint8)
    assert reference.compare(current)["correlation"] > 0.999
