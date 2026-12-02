"""Recover a final sparse pair using corroborated wrist endpoint projections."""

from collections import deque

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from high_view_late_endbands_policy import HighViewLateEndBands, HighViewLateEndBandsDiagnostic
from high_view_late_endbands_policy import make_candidate as make_control
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic
from vacant_source_endbands_policy import REAR_AMBIGUOUS, vacant_rear_geometry


OFFSETS_M = (-0.003, 0.003)
MAX_SAMPLE_AGE = 5
MAX_MIDPOINT_SPREAD_M = 0.001
MAX_ROW_ERROR_M = 0.003
MAX_BROAD_ERROR_M = 0.003
MAX_OPENING_ERROR_M = 0.0015


def bounded_midpoint(result):
    if result is None:
        return None
    errors = np.array([
        result["relative_error_m"], abs(result["broad_error_m"]),
        result["opening_error_m"], result["uncertainty_m"],
    ])
    point = np.asarray(result["desired_pad_mid_world"], dtype=float)
    if (point.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(errors).all()
            or np.any(errors < 0)
            or np.any(errors > [MAX_ROW_ERROR_M, MAX_BROAD_ERROR_M, MAX_OPENING_ERROR_M, 0.0015])):
        return None
    return point


class ShiftedEndBandAlignment(HighViewLateEndBands):
    def __init__(self, geometry, vision, reader, emit):
        super().__init__(geometry, vision, reader, emit)
        self.last_window = None
        self.samples = {offset: deque(maxlen=3) for offset in OFFSETS_M}

    def corroborate(self, offset, result, step):
        samples = self.samples[offset]
        point = bounded_midpoint(result)
        if point is None:
            samples.clear()
            return None
        if samples and samples[-1][0] == step:
            return None
        while samples and step - samples[0][0] > MAX_SAMPLE_AGE:
            samples.popleft()
        samples.append((step, point.copy()))
        points = np.asarray([old_point for _, old_point in samples])
        if len(samples) == 3 and np.max(
            np.linalg.norm(points[:, None] - points[None, :], axis=2)
        ) <= MAX_MIDPOINT_SPREAD_M:
            return result
        return None

    def measure(self, observation, cameras, group, request):
        native = super().measure(observation, cameras, group, request)
        ids = None
        if native["state"] == "unknown" and native.get("reason") == REAR_AMBIGUOUS:
            ids = self.eligible_window(observation, group, request)
        window = self.high_view if ids is not None and self.current_rgb_support(observation, ids) else None
        if self.last_window != window:
            self.last_window = window
            for samples in self.samples.values():
                samples.clear()
        if window is None:
            return native

        center = np.asarray(group["center"], dtype=float)
        axis = np.asarray(group["rotation"], dtype=float)[:, 1]
        debug = getattr(self.vision, "v6_local_debug", None)
        corroborated = []
        current_points = []
        try:
            for offset in OFFSETS_M:
                shifted = {**group, "center": center + offset * axis}
                result = vacant_rear_geometry(self.original, observation, cameras, shifted, request)
                point = bounded_midpoint(result)
                if point is not None:
                    current_points.append(point)
                accepted = self.corroborate(offset, result, self.control.total_steps)
                if accepted is not None:
                    corroborated.append((offset, accepted))
        finally:
            self.vision.v6_local_debug = debug
        if not corroborated:
            return native
        if len(current_points) == 2 and np.linalg.norm(
            current_points[0] - current_points[1]
        ) > MAX_MIDPOINT_SPREAD_M:
            return native
        offset, result = min(corroborated, key=lambda row: row[1]["relative_error_m"])
        self.emit({
            "event": "measure_corroborated_shifted_endbands",
            "controller_step": self.control.total_steps,
            "source_slots": list(ids),
            "offset_m": offset,
            "state": result["state"],
            "measurement_id": result["measurement_id"],
            "support_steps": [step for step, _ in self.samples[offset]],
            "desired_pad_mid_world": np.asarray(result["desired_pad_mid_world"]).tolist(),
        })
        return result


class ShiftedEndBandAlignmentDiagnostic(HighViewLateEndBandsDiagnostic):
    def start(self, observation):
        RegisteredPostureDiagnostic.start(self, observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = ShiftedEndBandAlignment(
                geometry, self.inner.vision, self.occupancy_reader, self.emit_neural,
            )


def make_candidate():
    install_base_geometry_hook()
    return configured(ShiftedEndBandAlignmentDiagnostic)
