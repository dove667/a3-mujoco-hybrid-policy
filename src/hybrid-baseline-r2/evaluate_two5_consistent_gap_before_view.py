"""Preserve a corroborated live gap through invalid cached second-batch readings."""

from collections import deque
from copy import deepcopy

import numpy as np
from evaluate_two5_refresh_source_gap import RefreshSourceGap, RefreshSourceGapHybrid


class ConsistentSourceGap(RefreshSourceGap):
    def __init__(self, context):
        super().__init__(context)
        self.capture_before_source_gap_filter = self.controller._capture_alignment
        self.controller._capture_alignment = self.capture_consistent_gap
        self.gap_attempt = None
        self.live_source_gaps = deque(maxlen=2)
        self.reported_gap_attempt = None

    def capture_consistent_gap(self, observation, local):
        controller = self.controller
        capture = self.capture_before_source_gap_filter
        gap = local.get("gap_width_m")
        opening = local.get("recommended_opening")
        identity = local.get("measurement_id")
        if (
            controller.stage != "LOCAL_ALIGN" or controller.batch_index != 1
            or controller._alignment_attempt_views != 0
            or local.get("state") not in ("correct", "aligned")
            or float(local.get("confidence") or 0) < 0.75
            or max(controller._touch(observation)) >= 0.2
            or gap is None or opening is None or identity is None
        ):
            return capture(observation, local)

        attempt = controller.ledger["attempts"]
        if self.gap_attempt != attempt:
            self.live_source_gaps.clear()
            self.gap_attempt = attempt
        now = controller.total_steps
        point = np.asarray(local.get("desired_pad_mid_world"), dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            return capture(observation, local)

        if local.get("measurement_source") != "retained_world_gap_geometry":
            if float(gap) > 0.001 and (
                not self.live_source_gaps or self.live_source_gaps[-1][1]["measurement_id"] != identity
            ):
                self.live_source_gaps.append((now, deepcopy(local)))
            return capture(observation, local)
        if float(gap) > 0.001 or len(self.live_source_gaps) != 2:
            return capture(observation, local)

        (earlier_step, earlier), (_, recent) = self.live_source_gaps
        anchor = np.asarray(recent["desired_pad_mid_world"], dtype=float)
        if (
            now - earlier_step > 6
            or abs(earlier["recommended_opening"] - recent["recommended_opening"]) > 0.006
            or np.linalg.norm(anchor - earlier["desired_pad_mid_world"]) > 0.001
            or np.linalg.norm(anchor - point) > 0.002
        ):
            return capture(observation, local)

        if self.reported_gap_attempt != attempt:
            self.reported_gap_attempt = attempt
            self.log("consistent_live_source_gap_retained", cached_gap_mm=1000 * gap,
                     live_gap_mm=1000 * recent["gap_width_m"])
        return capture(observation, recent)


class ConsistentSourceGapHybrid(RefreshSourceGapHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, RefreshSourceGap):
            self.close()
            self.controller = ConsistentSourceGap(context)
            self.policy = self.controller
