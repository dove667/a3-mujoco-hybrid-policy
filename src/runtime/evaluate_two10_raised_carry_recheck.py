"""Allow a stationary slip check during raised, stably held transport."""

from collections import deque

from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from evaluate_two10_carry_slip_recheck import SLIP_REASON
from evaluate_two10_retained_return_after_recheck import RetainedReturnAfterRecheck
from instruction_policy import resolve_instruction


class RaisedCarryRecheck(RetainedReturnAfterRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.grip_history = deque(maxlen=4)

    def act(self, observation, task=""):
        controller = self.controller
        if controller.stage == "TRANSPORT":
            opening = float(observation["observation.state"][7])
            pads = tuple(float(value) for value in controller._touch(observation))
            self.grip_history.append((controller.batch_index, opening, pads))
        else:
            self.grip_history.clear()
        return super().act(observation, task)

    def check_before_recovery(self, reason, carrying=False):
        controller = self.controller
        if (
            reason != SLIP_REASON or not carrying or controller.stage != "TRANSPORT"
            or self.hover_z is None or controller.batch_index in self.used_batches
            or self.pending is not None or len(self.grip_history) != self.grip_history.maxlen
        ):
            return super().check_before_recovery(reason, carrying)

        wrist_z = float(controller._obs["observation.eef_pose"][2])
        above_hover = wrist_z - self.hover_z
        openings = [opening for _, opening, _ in self.grip_history]
        stable = (
            all(batch == controller.batch_index and 1.0 <= min(pads) <= max(pads) <= 2.2
                for batch, _, pads in self.grip_history)
            and max(openings) - min(openings) <= 0.0015
        )
        # Cover the observed 30 mm raised carry, with 5 mm tracking margin.
        if stable and 0.020 < above_hover <= 0.035:
            # The stationary check uses hover height only to decide admission.
            reference_height = self.hover_z
            try:
                self.hover_z = wrist_z
                result = super().check_before_recovery(reason, carrying)
            finally:
                self.hover_z = reference_height
            if self.pending is not None:
                self.log("raised_carry_recheck_started", above_hover_m=above_hover)
            return result
        return super().check_before_recovery(reason, carrying)


class RaisedCarryHybrid(PrefilledRowAnchor):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            standard = self.active
            standard.close()
            standard.controller = RaisedCarryRecheck(context)
            standard.policy = standard.controller
