"""Use confident initial RGB source geometry without changing grasp verification."""

import numpy as np
from source_x_bound import grid_group_xy

SOURCE_STAGES = {
    "SELECT", "SOURCE_OBSERVE", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN",
    "XY_COARSE", "ALIGN_OBSERVE", "ALIGN_RETURN", "DESCEND",
}
PITCH_M = .0088333333333333


class SourceXYPrior:
    def __init__(self, endpoints, probability, half_width=.0015):
        self.endpoints = np.asarray(endpoints, dtype=float).copy()
        self.probability = np.asarray(probability, dtype=float).copy()
        if self.endpoints.shape != (4,) or self.probability.shape != (80,):
            raise ValueError("Expected four source endpoint coordinates and 80 occupancy scores")
        if not np.isfinite(self.endpoints).all() or not np.isfinite(self.probability).all():
            raise ValueError("Non-finite public RGB prediction")
        if not 0 <= half_width <= .003:
            raise ValueError("Invalid XY half width")
        self.half_width = half_width
        self.disabled = set()
        self.last_reason = None

    def apply(self, scene, observation, request):
        self.last_reason = "outside_source_stage"
        if request.get("stage") not in SOURCE_STAGES:
            return None
        indices = tuple(request.get("planned_indices") or [])
        count = request.get("count", 0)
        if (count < 1 or len(indices) != count or any(type(x) not in (int, np.int64, np.int32) for x in indices)
                or indices != tuple(range(indices[0], indices[0] + count))
                or indices[0] < 0 or indices[-1] >= 80 or indices[0] // 20 != indices[-1] // 20):
            self.last_reason = "not_one_contiguous_source_window"
            return None
        key = request["batch_index"], indices
        if max(np.asarray(observation["observation.force"])[12:14]) > .4:
            self.disabled.add(key)
        if key in self.disabled:
            self.last_reason = "prior_disabled_after_pregrasp_contact"
            return None
        if min(self.probability[list(indices)]) < .95:
            self.last_reason = "initial_rgb_window_not_confirmed"
            return None
        group = scene.get("group")
        if not group or group.get("center") is None or abs(float(group.get("tilt_deg", 0))) > 10:
            self.last_reason = "missing_or_tilted_group"
            return None
        column, start = indices[0] // 20 + 1, indices[0] % 20
        xy = grid_group_xy(self.endpoints, column, start, count, PITCH_M)
        lower, upper = xy - self.half_width, xy + self.half_width
        center = np.asarray(group["center"], dtype=float).copy()
        center[:2] = np.clip(center[:2], lower, upper)
        group["center"] = center
        group["xy_position_source"] = "initial public RGB grid with RGB-confirmed window"
        local = scene.get("local_align") or {}
        # Preserve the visual confidence/state and all Z, width and orientation evidence.
        if local.get("state") in {"correct", "aligned"} and local.get("desired_pad_mid_world") is not None:
            desired = np.asarray(local["desired_pad_mid_world"], dtype=float).copy()
            desired[:2] = np.clip(desired[:2], lower, upper)
            local["desired_pad_mid_world"] = desired
        self.last_reason = "public_rgb_xy_prior_applied"
        return xy
