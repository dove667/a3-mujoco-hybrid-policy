"""Initialize same-model slip references from consistent public RGB measurements."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


class HeldReferenceConsensus:
    """Keep reference warmup bounded while preserving subsequent slip detection."""

    def __init__(self, emit):
        self.emit = emit
        self.key = None
        self.samples = deque(maxlen=3)
        self.reference = None
        self.last_measurement = None
        self.pending = False
        self.wait_actions = 0
        self.expired = False

    def observe(self, held, *, group_key, pads, opening):
        result = dict(held)
        if self.key is not None and self.key[0] != str(group_key):
            # The next grasp may be unobservable before its first fit; clear now.
            self.key = None
            self.samples.clear()
            self.reference = None
            self.last_measurement = None
            self.pending = False
            self.wait_actions = 0
            self.expired = False
        method = held.get("geometry_method")
        if method in {None, "unobserved"}:
            return result
        key = (str(group_key), method, held.get("geometry_generation"))
        if key != self.key:
            self.key = key
            self.samples.clear()
            self.reference = None
            self.last_measurement = None
            self.pending = (
                int(held.get("geometry_generation", 0) or 0) > 0
                and float(held.get("pose_confidence", 0) or 0) < .8
            )
            self.wait_actions = 0
            self.expired = False
        if self.reference is None and not self.pending:
            return result
        result["raw_same_model_slip_m"] = held.get("slip_m")
        result["raw_same_model_slip_rad"] = held.get("slip_rad")
        confidence = float(held.get("pose_confidence", 0) or 0)
        center = held.get("center_tool")
        rotation = held.get("rotation_tool")
        measurement = held.get("measurement_id")
        fresh = measurement is not None and measurement != self.last_measurement
        if fresh:
            self.last_measurement = measurement
        pads = np.asarray(pads, dtype=float)
        stable_touch = (
            pads.shape == (2,) and np.isfinite(pads).all()
            and min(pads) >= 1 and max(pads) <= 2.2
            and abs(pads[0] - pads[1]) <= .25
        )
        qualified = (
            confidence >= .8 and center is not None and rotation is not None
            and held.get("count") == held.get("pose_count_reference")
            and float(held.get("count_confidence", 0) or 0) >= .6
            and stable_touch
        )
        if self.reference is None and fresh:
            if qualified:
                self.samples.append((
                    np.asarray(center, dtype=float), np.asarray(rotation, dtype=float),
                    float(opening), measurement,
                ))
            else:
                self.samples.clear()
            if len(self.samples) == 3:
                centers = np.stack([row[0] for row in self.samples])
                spread = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
                angles = [
                    np.linalg.norm(Rotation.from_matrix(a[1].T @ b[1]).as_rotvec())
                    for a in self.samples for b in self.samples
                ]
                widths = [row[2] for row in self.samples]
                if spread.max() <= .002 and max(angles) <= np.deg2rad(8) and (
                    max(widths) - min(widths)
                ) * .085 <= .0008:
                    medoid = int(spread.sum(axis=1).argmin())
                    chosen = self.samples[medoid]
                    self.reference = (chosen[0].copy(), chosen[1].copy())
                    self.pending = False
                    self.emit({
                        "event": "held_reference_consensus",
                        "key": self.key, "measurements": [row[3] for row in self.samples],
                        "center_tool": chosen[0].tolist(),
                        "spread_m": float(spread.max()), "wait_actions": self.wait_actions,
                    })
        if self.reference is None:
            result.update(slip_m=None, slip_rad=None, slip_reference_state="pending")
        elif confidence >= .6 and center is not None and rotation is not None:
            result.update(
                slip_m=float(np.linalg.norm(np.asarray(center) - self.reference[0])),
                slip_rad=float(np.linalg.norm(Rotation.from_matrix(
                    self.reference[1].T @ np.asarray(rotation)
                ).as_rotvec())),
                slip_reference_state="confirmed_three_distinct_frames",
            )
        return result

    def advance_action(self):
        if self.pending:
            self.wait_actions += 1
            self.expired = self.wait_actions >= 12
        return self.expired
