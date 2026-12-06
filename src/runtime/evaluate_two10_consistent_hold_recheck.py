"""Confirm a stationary carry using consistent fresh fits during the existing recheck."""

import numpy as np

from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from evaluate_two10_short_batch_upright import ShortBatchUpright
from instruction_policy import resolve_instruction


class ConsistentHoldRecheck(ShortBatchUpright):
    def estimate_with_anchor(self, observation, request):
        pending = self.pending
        scene = super().estimate_with_anchor(observation, request)
        if pending is None or self.pending is None or self.stop_reason == "grip_changed":
            return scene

        held = scene.get("held") or {}
        vision = self.policy.active.vision
        identifier = held.get("measurement_id")
        generation = held.get("geometry_generation")
        controller = self.controller
        pads = controller._touch(observation)
        opening = float(observation["observation.state"][7])
        residual = held.get("residual_px")
        fits = pending.setdefault("moderate_fits", [])
        if (
            identifier is None or held.get("measurement_step") != vision.step
            or generation is None or generation != pending["generation"]
            or not pending["samples"] or held.get("count") != controller.count
            or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.55
            or float(held.get("iou") or 0) < 0.85
            or residual is None or not 0 <= residual <= 1.2
            or not 1.0 <= min(pads) <= max(pads) <= 2.2
            or abs(opening - pending["opening"]) > 0.001
            or held.get("center_tool") is None or held.get("rotation_tool") is None
        ):
            fits.clear()
            return scene
        if any(fit[0] == identifier for fit in fits):
            return scene
        center = np.asarray(held["center_tool"], dtype=float)
        rotation = np.asarray(held["rotation_tool"], dtype=float)
        if center.shape != (3,) or rotation.shape != (3, 3) or not (
            np.isfinite(center).all() and np.isfinite(rotation).all()
        ):
            fits.clear()
            return scene
        fits.append((identifier, center.copy(), rotation.copy()))
        if len(fits) < 3:
            return scene

        accepted = fits[-3:]
        centers = np.stack([fit[1] for fit in accepted])
        reference_center, reference_rotation = pending["samples"][-1]
        spread = float(np.linalg.norm(np.ptp(centers, axis=0)))
        separation = float(np.max(np.linalg.norm(centers - reference_center, axis=1)))
        min_cosine = min((np.trace(reference_rotation.T @ fit[2]) - 1) / 2 for fit in accepted)
        if spread > 0.001 or separation > 0.002 or min_cosine < np.cos(np.deg2rad(8)):
            return scene

        vision.v6_held_reference = (centers.mean(axis=0), accepted[-1][2])
        controller._slip_exceedances = 0
        self.pending = None
        self.stop_reason = None
        self.log("carry_recheck_consistent_fits", spread_mm=1000 * spread, separation_mm=1000 * separation)
        return {**scene, "held": {**held, "slip_m": 0.0}}


class ConsistentHoldHybrid(PrefilledRowAnchor):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            standard = self.active
            standard.close()
            standard.controller = ConsistentHoldRecheck(context)
            standard.policy = standard.controller
