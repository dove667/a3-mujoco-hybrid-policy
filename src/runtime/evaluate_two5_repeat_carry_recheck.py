"""Allow one repeat stationary check after a fresh but receding slip alarm."""

from collections import deque

import numpy as np
from evaluate_two5_airborne_recheck import SLIP_REASON
from evaluate_two5_early_gap_carry import EarlyGapCarry, EarlyGapCarryHybrid


class RepeatCarryRecheck(EarlyGapCarry):
    def __init__(self, context, front_row):
        super().__init__(context, front_row)
        self.last_confirmed_carry = None
        self.rechecked_again = set()
        self.alarm_frames = deque(maxlen=2)

    def estimate(self, observation, request):
        step = len(self.trace)
        batch = self.controller.batch_index
        was_pending = self.pending is not None
        scene = super().estimate(observation, request)
        if self.controller.stage != "TRANSPORT":
            self.alarm_frames.clear()
            self.last_confirmed_carry = None
            return scene
        if was_pending and self.pending is None and self.stop_reason is None:
            self.last_confirmed_carry = (batch, step)
            self.alarm_frames.clear()

        held = scene.get("held") or {}
        identity = held.get("measurement_id")
        if (
            held.get("measurement_current") and identity is not None
            and held.get("count") == 5 and float(held.get("count_confidence") or 0) >= 0.65
            and float(held.get("pose_confidence") or 0) >= 0.6
            and held.get("geometry_generation") is not None
            and float(held.get("slip_m") or 0) > 0.004
        ):
            self.alarm_frames.append(
                (step, identity, held["geometry_generation"], float(held["slip_m"])),
            )
        return scene

    def check_before_recovery(self, reason, carrying=False):
        control = self.controller
        step = len(self.trace)
        batch = control.batch_index
        last = self.last_confirmed_carry
        if (
            reason != SLIP_REASON or not carrying or control.stage != "TRANSPORT" or batch != 1
            or last is None or batch != last[0]
            or self.pending is not None or batch in self.rechecked_again
            or batch not in self.used_batches or not 0 < step - last[1] <= 14
            or len(self.alarm_frames) < 2
        ):
            return super().check_before_recovery(reason, carrying)

        earlier, current = self.alarm_frames
        pads = control._touch(control._obs)
        if (
            earlier[0] != step - 1 or current[0] != step or earlier[1] == current[1]
            or earlier[2] != current[2] or not 0.004 < current[3] < earlier[3] <= 0.010
            or not 1.15 <= min(pads) <= max(pads) <= 1.85 or not np.isfinite(pads).all()
        ):
            return super().check_before_recovery(reason, carrying)

        self.rechecked_again.add(batch)
        self.used_batches.remove(batch)
        try:
            result = super().check_before_recovery(reason, carrying)
        finally:
            self.used_batches.add(batch)
        if self.pending is not None:
            self.log("repeat_carry_recheck_started", previous_mm=earlier[3] * 1000,
                     current_mm=current[3] * 1000)
        return result


class RepeatCarryRecheckHybrid(EarlyGapCarryHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, EarlyGapCarry):
            self.close()
            self.controller = RepeatCarryRecheck(context, lambda: self.initial_y)
            self.policy = self.controller
