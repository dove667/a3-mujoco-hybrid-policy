"""Record source-gap measurements as the existing RGB estimator produces them."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control


__all__ = ["make_candidate", "make_control"]

NEAR_STAGES = {"APPROACH", "ALIGN_APPROACH", "ALIGN_OBSERVE", "ALIGN_RETURN", "LOCAL_ALIGN", "XY_COARSE"}
MEASURED_VALUES = (
    "state", "reason", "confidence", "measurement_id", "visible_peak_count", "gap_width_m",
    "relative_error_m", "broad_error_m", "opening_error_m", "uncertainty_m", "recommended_opening",
)
MAX_IMAGES = 12


def clearance_margin(measurement):
    values = [measurement.get(key) for key in ("gap_width_m", "relative_error_m", "uncertainty_m")]
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    gap, relative, uncertainty = values
    return (gap - 0.001) / 2 - abs(relative) - uncertainty


class LiveRearGap:
    def __init__(self, vision, directory, emit):
        self.vision = vision
        self.directory = directory
        self.emit = emit
        self.raw = vision._v7_measure_local_alignment
        self.local = vision._v6_local_alignment
        self.raw_hook = self.measure_raw
        self.local_hook = self.measure_local
        self.last_raw = None
        self.saved = set()
        vision._v7_measure_local_alignment = self.raw_hook
        vision._v6_local_alignment = self.local_hook

    def restore(self):
        if self.vision._v7_measure_local_alignment is not self.raw_hook or self.vision._v6_local_alignment is not self.local_hook:
            raise ValueError("Unexpected rear-gap telemetry wrapper")
        self.vision._v7_measure_local_alignment = self.raw
        self.vision._v6_local_alignment = self.local

    def measure_raw(self, observation, cameras, group, request):
        result = self.raw(observation, cameras, group, request)
        self.last_raw = {key: result.get(key) for key in MEASURED_VALUES}
        return result

    def preserve_wrist(self, observation, phase, record):
        width = record["gap_width_m"]
        if width is None:
            return None
        category = (phase, width <= 0.001)
        if category in self.saved or len(self.saved) >= MAX_IMAGES:
            return None
        rgb = np.asarray(observation["observation.images.left_wrist"])
        name = f"rear-gap-step-{self.vision.step:05d}-left_wrist.png"
        path = self.directory / name
        if path.exists() or not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Cannot preserve wrist sample {path}")
        self.saved.add(category)
        return {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def measure_local(self, observation, cameras, group, request):
        self.last_raw = None
        result = self.local(observation, cameras, group, request)
        stage = str(request.get("stage", "")).upper()
        if request.get("batch_index") != 0 or stage not in NEAR_STAGES or self.last_raw is None:
            return result
        camera = cameras.get("left_wrist", {})
        self.emit({
            "event": "public_live_rear_gap_sample", "vision_step": self.vision.step,
            "stage": stage, "source_indices": list(group["indices"]), "group_tilt_deg": group.get("tilt_deg"),
            "raw": self.last_raw, "raw_margin_m": clearance_margin(self.last_raw),
            "accepted": {key: result.get(key) for key in (*MEASURED_VALUES, "cache_state", "measurement_source")},
            "accepted_margin_m": clearance_margin(result),
            "camera_position_m": np.asarray(camera.get("pos", [])).tolist(),
            "camera_rotation": np.asarray(camera.get("rotation", [])).tolist(),
            "camera_fovy_deg": camera.get("fovy"),
            "eef_pose": np.asarray(observation["observation.eef_pose"])[:7].tolist(),
            "pads_n": np.asarray(observation["observation.force"])[12:14].tolist(),
            "opening": float(observation["observation.state"][7]),
            "wrist_image": self.preserve_wrist(observation, stage, self.last_raw),
        })
        return result


class LiveRearGapDiagnostic(Stable90Diagnostic):
    rear_gap_telemetry = None

    def remove_rear_gap_telemetry(self):
        if self.rear_gap_telemetry is not None:
            self.rear_gap_telemetry.restore()
            self.rear_gap_telemetry = None

    def reset(self, context):
        self.remove_rear_gap_telemetry()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch and len(self.inner.controller.slots) == 20:
            self.rear_gap_telemetry = LiveRearGap(
                self.inner.vision, Path(os.environ["A3_PUBLIC_FRAME_DIR"]), self.emit_neural,
            )

    def close(self):
        self.remove_rear_gap_telemetry()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(LiveRearGapDiagnostic)
