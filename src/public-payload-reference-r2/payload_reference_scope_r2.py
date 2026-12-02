"""Retain a public lift-time payload pose when independent carry evidence agrees."""

import copy

import numpy as np
from payload_appearance_reference import PayloadAppearanceReference


def public_wrist_payload_mask(rgb):
    red, green, blue = np.asarray(rgb, dtype=float).transpose(2, 0, 1)
    mask = (red > 160) & (green > 110) & (blue < 140)
    mask &= (red > 1.05 * green) & (green > 1.3 * blue)
    roi = np.zeros(mask.shape, dtype=bool)
    if mask.shape != (256, 256):
        return roi
    roi[100:195, 98:153] = True
    return mask & roi


class PayloadReferenceScope:
    """Wrap one controller instance; all non-carry phases use unchanged observations."""

    def __init__(self, control, emit, *, minimum_correlation=0.9, preserve=None):
        self.control, self.emit = control, emit
        self.minimum_correlation = float(minimum_correlation)
        if not 0 <= self.minimum_correlation <= 1:
            raise ValueError("Correlation threshold outside[0,1]")
        self.preserve = preserve
        self.capture_deadline = None
        self.source_high = None
        self.original_act = control.act
        self.batch = None
        self.reference = None
        self.appearance = None
        self.stable_frames = 0
        self.installed = True
        self.wrapper = self.act
        control.act = self.wrapper

    def contact_ok(self, observation):
        pads = np.asarray(self.control._touch(observation), dtype=float)
        return bool(
            pads.size == 2 and np.isfinite(pads).all()
            and pads.min() >= 0.1 and pads.max() <= 5
            and pads.max() / max(pads.min(), 0.1) <= 2
        )

    def reject_capture(self, reason, held):
        self.emit({
            "event": "reject_public_payload_reference",
            "batch": self.batch, "motor": self.control.total_steps,
            "reason": reason,
            "pose_confidence": held.get("pose_confidence"),
            "count_confidence": held.get("count_confidence"),
            "measurement_current": held.get("measurement_current"),
            "age_steps": held.get("age_steps"),
        })

    def capture(self, observation, held, motor, stage):
        if held.get("measurement_current") is not True or held.get("age_steps") != 0:
            self.reject_capture("held_fit_not_fresh", held)
            return
        source_slip = float(held.get("slip_m", 0) or 0)
        if not np.isfinite(source_slip) or source_slip > 0.004:
            self.reject_capture("source_fit_already_changed", held)
            return
        rgb = observation.get("observation.images.left_wrist")
        center, rotation = held.get("center_tool"), held.get("rotation_tool")
        if (
            rgb is None or center is None or rotation is None
            or held.get("count") is None or held.get("width_m") is None
            or float(held.get("pose_confidence", 0) or 0) < 0.8
            or float(held.get("count_confidence", 0) or 0) < 0.6
            or not self.contact_ok(observation)
        ):
            self.reject_capture("public_pose_or_contact_not_qualified", held)
            return
        pose = np.asarray(center, dtype=float)
        orientation = np.asarray(rotation, dtype=float)
        if (
            pose.shape != (3,) or orientation.shape != (3, 3)
            or not np.isfinite(pose).all() or not np.isfinite(orientation).all()
        ):
            self.reject_capture("invalid_public_pose", held)
            return
        appearance = PayloadAppearanceReference(rgb, public_wrist_payload_mask(rgb))
        if appearance.compare(rgb)["correlation"] is None:
            self.reject_capture("insufficient_foreground_texture", held)
            return
        self.appearance = appearance
        self.reference = copy.deepcopy(held)
        self.reference_opening = float(self.control.opening)
        self.reference_motor = motor
        self.capture_deadline = None
        images = self.preserve(observation, f"payload-ref-b{self.batch}-m{motor}") if self.preserve else None
        self.emit({
            "event": "capture_public_payload_reference",
            "batch": self.batch, "motor": motor, "acquisition_stage": stage,
            "minimum_correlation": self.minimum_correlation,
            "count": held["count"], "center_tool": held["center_tool"],
            "width_m": held["width_m"],
            "pose_confidence": held["pose_confidence"],
            "measurement_id": held.get("measurement_id"),
            "images": images,
        })

    def filter_scene(self, observation, scene):
        held = scene.get("held") or {}
        rgb = observation.get("observation.images.left_wrist")
        if self.reference is None or rgb is None:
            self.stable_frames = 0
            return scene
        if np.asarray(rgb).shape != self.appearance.shape:
            self.stable_frames = 0
            return scene
        reference = self.reference
        correlation = self.appearance.compare(rgb)["correlation"]
        consistent = bool(
            correlation is not None and correlation >= self.minimum_correlation
            and self.contact_ok(observation)
            and held.get("count") == reference["count"]
            and float(held.get("count_confidence", 0) or 0) >= 0.6
            and held.get("width_m") is not None
            and abs(float(held["width_m"]) - float(reference["width_m"])) <= 0.001
            and abs(float(self.control.opening) - self.reference_opening) <= 0.01
        )
        self.stable_frames = self.stable_frames + 1 if consistent else 0
        slip = float(held.get("slip_m", scene.get("slip_m", 0)) or 0)
        if self.stable_frames < 2 or slip <= 0.004:
            return scene
        filtered = copy.deepcopy(scene)
        update = filtered["held"]
        for key in ("center_tool", "rotation_tool", "pose_confidence"):
            update[key] = copy.deepcopy(reference[key])
        update["slip_m"] = 0.0
        self.emit({
            "event": "retain_public_payload_reference",
            "batch": self.batch, "motor": self.control.total_steps,
            "reference_motor": self.reference_motor,
            "wrist_foreground_correlation": correlation,
            "consecutive_agreeing_frames": self.stable_frames,
            "raw_fitted_slip_m": slip,
            "retained_public_center_tool": reference["center_tool"],
            "scope": "TRANSPORT only; width, count, contact and clamp unchanged",
        })
        return filtered

    def act(self, observation, scene):
        control = self.control
        if control.batch_index != self.batch:
            self.batch = control.batch_index
            self.reference = self.appearance = None
            self.stable_frames = 0
            self.capture_deadline = None
            self.source_high = None
        previous = control.stage
        motor = control.total_steps
        held = scene.get("held") or {}
        if previous != "TRANSPORT":
            self.stable_frames = 0
        if previous == "TRANSPORT" and self.reference is None and self.capture_deadline is not None:
            pose = np.asarray(observation["observation.eef_pose"], dtype=float)[:3]
            within = motor <= self.capture_deadline and np.linalg.norm(pose - self.source_high) <= 0.005
            if within:
                self.capture(observation, held, motor, previous)
            else:
                self.reject_capture("outside_source_high_window", held)
                self.capture_deadline = None
        filtered = self.filter_scene(observation, scene) if previous == "TRANSPORT" else scene
        action = self.original_act(observation, filtered)
        if previous == "LIFT" and control.stage == "TRANSPORT":
            self.source_high = np.asarray(observation["observation.eef_pose"], dtype=float)[:3].copy()
            self.capture_deadline = motor + 3
            self.capture(observation, held, motor, previous)
        return action

    def restore(self):
        if not self.installed:
            return
        if self.control.act is not self.wrapper:
            raise ValueError("Another component replaced the payload-reference hook")
        self.control.act = self.original_act
        self.installed = False
