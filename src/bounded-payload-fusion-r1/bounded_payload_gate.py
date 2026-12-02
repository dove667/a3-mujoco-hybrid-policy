"""Commit a small payload-center bias only from repeated public measurements."""
from collections import deque

import numpy as np


class BoundedPayloadGate:
    def __init__(self):
        self.key = None
        self.seen_measurements = set()
        self.history = deque(maxlen=3)
        self.bias = None

    def observe(self, key, measurement, stage, confidence, delta):
        if key != self.key:
            self.key = key
            self.seen_measurements.clear()
            self.history.clear()
            self.bias = None
        if self.bias is not None:
            return self.bias
        if measurement in self.seen_measurements:
            return None
        self.seen_measurements.add(measurement)
        if (stage not in {"TRIAL_LIFT", "LIFT", "TRANSPORT"}
                or not np.isfinite([confidence, delta]).all()
                or confidence < .85 or not .002 <= abs(delta) <= .006):
            self.history.clear()
            return None
        self.history.append(float(delta))
        if len(self.history) == 3 and np.ptp(self.history) <= .001:
            self.bias = float(np.clip(np.median(self.history), -.004, .004))
        return self.bias
