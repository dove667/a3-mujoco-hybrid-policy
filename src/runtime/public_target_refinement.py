"""Refine a provisional target anchor using repeated public visual observations."""

import math

import numpy as np


class StaticTargetRefinement:
    """Keep a short measurement history for one target and one carried packet."""

    def __init__(self, gain=0.5, maximum_shift_m=0.003):
        if not 0 <= gain <= 1 or not 0 < maximum_shift_m <= 0.006:
            raise ValueError("Require bounded fusion gain and shift")
        self.gain = gain
        self.maximum_shift_m = maximum_shift_m
        self.pending = None

    def observe(self, motor, box):
        candidate = box.get("update_rejected")
        if candidate is None or box.get("anchor_confirmed", True):
            return None
        anchor = np.asarray(box.get("center", []), dtype=float)
        center = np.asarray(candidate.get("candidate_center", []), dtype=float)
        yaw = float(box.get("yaw", float("nan")))
        candidate_yaw = float(candidate.get("candidate_yaw", float("nan")))
        if anchor.shape != (3,) or center.shape != (3,):
            return None
        if not np.isfinite(np.r_[anchor, center, yaw, candidate_yaw]).all():
            return None
        if not 0.6 <= float(box.get("confidence", 0)) <= 1:
            return None
        innovation = center - anchor
        yaw_change = abs((candidate_yaw - yaw + math.pi) % (2 * math.pi) - math.pi)
        if (
            np.linalg.norm(innovation[:2]) > 0.006
            or abs(innovation[2]) > 0.001
            or yaw_change > 0.06
        ):
            return None
        signature = (box.get("geometry_version"), tuple(anchor), yaw)
        pending = self.pending
        if pending is not None and pending["signature"] == signature:
            gap = motor - pending["motor"]
            repeated = (
                np.array_equal(center, pending["center"])
                and candidate_yaw == pending["candidate_yaw"]
            )
            if repeated or gap < 3:
                return None
            coherent = np.linalg.norm(center[:2] - pending["center"][:2]) <= 0.0015
            if gap <= 40 and coherent:
                refined_center = (center + pending["center"]) / 2
                offset = self.gain * (refined_center - anchor)
                offset[2] = 0
                length = np.linalg.norm(offset)
                if length > self.maximum_shift_m:
                    offset *= self.maximum_shift_m / length
                return {
                    "measurement_motors": [pending["motor"], motor],
                    "anchor_center": anchor.tolist(),
                    "confirmed_candidate_center": refined_center.tolist(),
                    "gain": self.gain,
                    "maximum_shift_m": self.maximum_shift_m,
                    "offset_world_m": offset.tolist(),
                }
        self.pending = {
            "motor": motor,
            "center": center.copy(),
            "candidate_yaw": candidate_yaw,
            "signature": signature,
        }
        return None
