"""Measure texture consistency only at a fixed reference payload foreground."""

import numpy as np


class PayloadAppearanceReference:
    """Compare public RGB appearance, leaving contact and control decisions external."""

    def __init__(self, rgb, mask):
        self.mask = np.asarray(mask).astype(bool)
        self.shape = np.asarray(rgb).shape
        self.reference = np.asarray(rgb, dtype=float)[self.mask]
        self.reference = self.reference - self.reference.mean(0) if self.reference.size else self.reference
        self.energy = float((self.reference**2).sum())

    def compare(self, rgb):
        if np.asarray(rgb).shape != self.shape:
            raise ValueError("Reference and current wrist camera sizes differ")
        result = {"foreground_pixels": int(self.mask.sum()), "correlation": None}
        if result["foreground_pixels"] < 100 or self.energy < 1:
            return result
        current = np.asarray(rgb, dtype=float)[self.mask]
        current = current - current.mean(0)
        denominator = np.sqrt(self.energy * float((current**2).sum()))
        if denominator < 1:
            return result
        result["correlation"] = float(np.clip((self.reference * current).sum() / denominator, -1, 1))
        return result
