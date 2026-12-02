"""Track appearance points on the payload in a gripper-mounted RGB camera."""

import cv2
import numpy as np


class WristPayloadTracker:
    """Report image displacement from a fixed, externally confirmed payload view."""

    def __init__(self, rgb, payload_mask):
        self.previous = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.points = cv2.goodFeaturesToTrack(
            self.previous, maxCorners=64, qualityLevel=0.02,
            minDistance=3, mask=np.asarray(payload_mask, dtype=np.uint8),
        )
        self.reference = None if self.points is None else self.points.copy()
        self.initial_count = 0 if self.points is None else len(self.points)

    def update(self, rgb):
        current = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self.points is None or len(self.points) < 6:
            return {"status": "unresolved", "tracked_points": 0}
        moved, forward_ok, _ = cv2.calcOpticalFlowPyrLK(
            self.previous, current, self.points, None,
            winSize=(15, 15), maxLevel=2,
        )
        if moved is None:
            self.points = None
            return {"status": "unresolved", "tracked_points": 0}
        returned, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
            current, self.previous, moved, None,
            winSize=(15, 15), maxLevel=2,
        )
        if returned is None:
            self.points = None
            return {"status": "unresolved", "tracked_points": 0}
        consistency = np.linalg.norm(returned - self.points, axis=2).reshape(-1)
        keep = forward_ok.reshape(-1).astype(bool)
        keep &= backward_ok.reshape(-1).astype(bool) & (consistency < 0.75)
        keep &= np.isfinite(moved).all(axis=(1, 2))
        self.points = moved[keep]
        self.reference = self.reference[keep]
        self.previous = current
        count = len(self.points)
        result = {
            "status": "unresolved",
            "tracked_points": count,
            "retained_fraction": count / max(self.initial_count, 1),
        }
        if count < 6 or result["retained_fraction"] < 0.5:
            return result
        spread = np.ptp(self.reference[:, 0], axis=0)
        if spread[0] < 8 or spread[1] < 20:
            return result
        displacements = np.linalg.norm(self.points - self.reference, axis=2).reshape(-1)
        median = float(np.median(displacements))
        upper = float(np.quantile(displacements, 0.95))
        result.update(
            median_displacement_px=median,
            p95_displacement_px=upper,
            status="stable" if median <= 2 and upper <= 3.5 else "moved",
        )
        return result
