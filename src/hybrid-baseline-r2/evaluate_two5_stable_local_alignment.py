"""Filter contradictory broad-axis RGB estimates during contact-free alignment."""

from collections import deque
import sys

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two5_source_column_guard import GuardedSourceColumn


class StableLocalAlignment(GuardedSourceColumn):
    def __init__(self, context):
        super().__init__(context)
        self.controller = self.policy.active.controller
        self.capture = self.controller._capture_alignment
        self.controller._capture_alignment = self.capture_alignment
        self.readings = deque(maxlen=7)
        self.attempt = None
        self.logged_attempts = set()

    def capture_alignment(self, observation, local):
        controller = self.controller
        point = np.asarray(local.get("desired_pad_mid_world"), dtype=float)
        identifier = local.get("measurement_id", local.get("measurement_step"))
        if (
            controller.stage != "LOCAL_ALIGN" or identifier is None
            or local.get("state") not in ("correct", "aligned") or local.get("confidence", 0) < 0.6
            or point.shape != (3,) or not np.all(np.isfinite(point))
            or max(controller._touch(observation)) >= 0.2
        ):
            return self.capture(observation, local)

        attempt = (controller.batch_index, controller.ledger["attempts"])
        if self.attempt != attempt:
            self.readings.clear()
            self.attempt = attempt
        now = controller.total_steps
        if not self.readings or self.readings[-1][0] != identifier:
            self.readings.append((identifier, now, point.copy()))
        samples = [reading for _, step, reading in self.readings if now - step <= 25]
        if len(samples) < 3:
            return self.capture(observation, local)

        broad = np.asarray(controller._selected_rotation[:, 0], dtype=float).copy()
        broad[2] = 0
        broad_norm = np.linalg.norm(broad)
        if broad_norm < 0.5:
            return self.capture(observation, local)
        broad /= broad_norm
        positions = np.asarray(samples) @ broad
        changes = np.diff(positions)
        if not (changes.min() < -0.001 and changes.max() > 0.001):
            return self.capture(observation, local)

        correction = float(np.median(positions) - point @ broad)
        if attempt not in self.logged_attempts:
            self.logged_attempts.add(attempt)
            print(f"Filtered local broad-axis reversals at step {now}, batch {attempt[0]}, "
                  f"range {np.ptp(positions) * 1000:.2f} mm, samples {len(samples)}", flush=True)
        return self.capture(observation, {**local, "desired_pad_mid_world": point + broad * correction})


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {"baseline": GuardedSourceColumn, "candidate": StableLocalAlignment}[variant]
    evaluation.main()
