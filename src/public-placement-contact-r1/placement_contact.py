"""Detect a new asymmetric contact using only public pad forces and carry history."""

import numpy as np


def asymmetric_placement_contact(pad_forces, carry_reference_n):
    pads = np.asarray(pad_forces, dtype=float)
    reference = float(carry_reference_n)
    if pads.shape != (2,) or not np.isfinite(pads).all() or not np.isfinite(reference) or reference < 0:
        raise ValueError("Require two finite public pad forces and a nonnegative reference")
    pads = np.maximum(pads, 0)
    return bool(
        pads.max() > max(5.0, 3 * reference)
        and pads.max() / max(float(pads.min()), 0.1) > 4
    )
