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

    def __init__(self, control, emit):
        self.control, self.emit = control, emit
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

    def capture(self, observation, held):
        rgb = observation.get("observation.images.left_wrist")
        center, rotation = held.get("center_tool"), held.get("rotation_tool")
        if (
            rgb is None or center is None or rotation is None
            or held.get("count") is None or held.get("width_m") is None
            or float(held.get("pose_confidence", 0) or 0) < 0.8
            or float(held.get("count_confidence", 0) or 0) < 0.6
            or not self.contact_ok(observation)
        ):
            return
        pose = np.asarray(center, dtype=float)
        orientation = np.asarray(rotation, dtype=float)
        if pose.shape != (3,) or orientation.shape != (3, 3):
            return
        if not np.isfinite(pose).all() or not np.isfinite(orientation).all():
            return
        self.appearance = PayloadAppearanceReference(rgb, public_wrist_payload_mask(rgb))
        self.reference = copy.deepcopy(held)
        self.reference_opening = float(self.control.opening)
        self.reference_motor = self.control.total_steps - 1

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
            correlation is not None and correlation >= 0.9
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
        previous = control.stage
        if previous != "TRANSPORT":
            self.stable_frames = 0
        filtered = self.filter_scene(observation, scene) if previous == "TRANSPORT" else scene
        action = self.original_act(observation, filtered)
        if previous == "LIFT" and control.stage == "TRANSPORT":
            self.capture(observation, scene.get("held") or {})
        return action

    def restore(self):
        if not self.installed:
            return
        if self.control.act is not self.wrapper:
            raise ValueError("Another component replaced the payload-reference hook")
        self.control.act = self.original_act
        self.installed = False
