"""Measure endpoint observability across registered early wrist views."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from dual_target_continuation import install_base_geometry_hook
from high_view_late_endbands_policy import HighViewLateEndBands, HighViewLateEndBandsDiagnostic
from high_view_late_endbands_policy import make_candidate as make_control
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic
from vacant_source_endbands_policy import ALIGNMENT_STAGES


APPROACH_STAGES = {"APPROACH", "ALIGN_APPROACH"}
SCAN_OFFSETS_M = (0.0, -0.003, 0.003)
RESULT_FIELDS = (
    "state", "reason", "confidence", "visible_peak_count",
    "relative_error_m", "opening_error_m", "broad_error_m",
)


class EarlyEndbandProbe(HighViewLateEndBands):
    def __init__(self, geometry, vision, reader, emit):
        super().__init__(geometry, vision, reader, emit)
        self.saved_images = set()

    def measure(self, observation, cameras, group, request):
        result = super().measure(observation, cameras, group, request)
        stage = str(request.get("stage", "")).upper()
        if self.high_view is None or stage not in APPROACH_STAGES | ALIGNMENT_STAGES:
            return result
        batch, slots, start = self.high_view
        if (tuple(group.get("indices", ())) != slots or request.get("count") != len(slots)
                or request.get("batch_index") != batch or not self.current_rgb_support(observation, slots)):
            return result

        center = np.asarray(group["center"], dtype=float)
        axis = np.asarray(group["rotation"], dtype=float)[:, 1]
        terminal_request = {**request, "source_start_index": 20 - len(slots)}
        debug = getattr(self.vision, "v6_local_debug", None)
        variants = []
        try:
            for offset in SCAN_OFFSETS_M:
                window = {**group, "center": center + offset * axis}
                raw = self.original(observation, cameras, window, terminal_request)
                point = raw.get("desired_pad_mid_world")
                variants.append({
                    "row_offset_m": offset, **{k: raw.get(k) for k in RESULT_FIELDS},
                    "pad_mid_world": None if point is None else np.asarray(point).tolist(),
                })
        finally:
            self.vision.v6_local_debug = debug

        visible = any(row["visible_peak_count"] == len(slots) and row["confidence"] >= 0.8
                      for row in variants)
        self.emit({
            "event": "probe_early_endband_visibility",
            "controller_step": self.control.total_steps, "stage": stage,
            "high_view_age": self.control.total_steps - start,
            "group_center": center.tolist(), "planned_slots": list(slots),
            "public_eef": np.asarray(observation["observation.eef_pose"][:7]).tolist(),
            "native_state": result["state"], "native_reason": result.get("reason"),
            "probes": variants,
            "wrist_image": self.preserve_wrist(observation, stage, visible),
        })
        return result

    def preserve_wrist(self, observation, stage, visible):
        key = stage, visible
        if key in self.saved_images or len(self.saved_images) >= 8:
            return None
        image = np.asarray(observation["observation.images.left_wrist"])
        directory = Path(os.environ["A3_PUBLIC_FRAME_DIR"])
        path = directory / f"early-endbands-{self.vision.step:04d}-{stage.lower()}-{int(visible)}-left.png"
        if path.exists() or not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Cannot preserve wrist probe at {path}")
        self.saved_images.add(key)
        return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class EarlyEndbandProbeDiagnostic(HighViewLateEndBandsDiagnostic):
    def start(self, observation):
        RegisteredPostureDiagnostic.start(self, observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = EarlyEndbandProbe(
                geometry, self.inner.vision, self.occupancy_reader, self.emit_neural,
            )


def make_candidate():
    install_base_geometry_hook()
    return configured(EarlyEndbandProbeDiagnostic)
