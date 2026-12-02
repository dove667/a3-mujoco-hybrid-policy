"""Map novel chromatic slot patches toward the original model's nominal color."""
import cv2
import numpy as np


def canonicalize_cookie_patches(patches):
    values = np.asarray(patches)
    if values.ndim != 4 or values.shape[-1] != 3 or values.dtype != np.uint8:
        raise ValueError("Require NHWC uint8 RGB patches")
    result = values.copy()
    changed = 0
    for index, patch in enumerate(values):
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        mask = (hsv[..., 1] >= 80) & (hsv[..., 2] >= 25)
        if mask.sum() < 8:
            continue
        hue = float(np.median(hsv[..., 0][mask]))
        saturation = float(np.median(hsv[..., 1][mask]))
        value = float(np.percentile(hsv[..., 2][mask], 90))
        hue_distance = min(abs(hue - 20), 180 - abs(hue - 20))
        # Nominal golden inputs pass through unchanged, including their confidence.
        if hue_distance < 8 and value >= 165:
            continue
        adjusted = hsv.copy()
        adjusted[..., 0][mask] = np.mod(
            hsv[..., 0][mask].astype(float) + 20 - hue, 180).astype(np.uint8)
        adjusted[..., 1][mask] = np.clip(
            hsv[..., 1][mask] * min(2., 220 / max(saturation, 1)), 0, 255).astype(np.uint8)
        adjusted[..., 2][mask] = np.clip(
            hsv[..., 2][mask] * min(3., 230 / max(value, 1)), 0, 255).astype(np.uint8)
        transformed = cv2.cvtColor(adjusted, cv2.COLOR_HSV2RGB)
        # Preserve neutral rims/floor exactly; the original observation is never mutated.
        result[index][mask] = transformed[mask]
        changed += 1
    return result, changed
