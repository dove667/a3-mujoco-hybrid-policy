"""Carry early-aligned loads through a short, force-confirmed visual disagreement."""

from collections import deque

import numpy as np
from evaluate_two5_airborne_recheck import SLIP_REASON
from evaluate_two5_consistent_gap_before_view import ConsistentSourceGap
from evaluate_two5_stable_corrected_descent import StableCorrectedDescent, StableCorrectedDescentHybrid


class EarlyGapCarry(StableCorrectedDescent, ConsistentSourceGap):
    def __init__(self, context, front_row):
        super().__init__(context, front_row)
        self.carry_grip = deque(maxlen=5)
        self.carry_alarm = None
        self.carry_confirmation = None
        self.carry_abort = False
        self.carry_used = False

    def estimate(self, observation, request):
        scene = super().estimate(observation, request)
        controller = self.controller
        if (
            controller.stage != "TRANSPORT" or controller.batch_index != 1
            or self.reported_gap_attempt is None or controller.ledger["attempts"] != self.reported_gap_attempt
        ):
            self.carry_grip.clear()
            self.carry_alarm = None
            self.carry_confirmation = None
            self.carry_abort = False
            return scene

        pads = controller._touch(observation)
        opening = float(observation["observation.state"][7])
        self.carry_grip.append((opening, pads.copy()))
        step = len(self.trace)
        held = scene.get("held") or {}
        slip = float(held.get("slip_m") or 0)
        if self.carry_confirmation is not None:
            start, reference_opening = self.carry_confirmation
            if step - start >= 14 or abs(reference_opening - opening) > 0.002 or min(pads) < 0.95 or max(pads) > 2.2 or slip > 0.012:
                self.carry_abort = True
                return scene
            return {**scene, "held": {**held, "slip_m": min(slip, 0.0035)}}

        identity = held.get("measurement_id")
        generation = held.get("geometry_generation")
        center = np.asarray(held.get("center_tool"), dtype=float)
        if (
            self.carry_used or held.get("count") != 5 or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.6 or not held.get("measurement_current")
            or identity is None or generation is None or not 0.004 < slip <= 0.010
            or center.shape != (3,) or not np.isfinite(center).all()
        ):
            return scene

        previous = self.carry_alarm
        self.carry_alarm = (step, identity, generation, center)
        wrist_z = float(observation["observation.eef_pose"][2])
        if (
            controller._slip_exceedances != 1 or previous is None or previous[0] != step - 1
            or previous[1] == identity or previous[2] != generation or np.linalg.norm(center - previous[3]) > 0.0035
            or len(self.carry_grip) != self.carry_grip.maxlen or self.hover_z is None
            or abs(wrist_z - self.hover_z) > 0.045
            or not all(1.15 <= min(force) <= max(force) <= 1.85 for _, force in self.carry_grip)
            or np.ptp([value for value, _ in self.carry_grip]) > 0.0015
        ):
            return scene

        self.carry_used = True
        self.carry_confirmation = (step, opening)
        self.log("early_gap_stable_carry_started", slip_mm=1000 * slip)
        return {**scene, "held": {**held, "slip_m": 0.0035}}

    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        if self.carry_abort and self.controller.stage == "TRANSPORT":
            self.carry_abort = False
            self.original_recovery(SLIP_REASON, carrying=True)
            return self.controller._hold(), False
        return super().pause_transport(observation, target, rotation, *args, **kwargs)


class EarlyGapCarryHybrid(StableCorrectedDescentHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, StableCorrectedDescent):
            self.close()
            self.controller = EarlyGapCarry(context, lambda: self.initial_y)
            self.policy = self.controller
