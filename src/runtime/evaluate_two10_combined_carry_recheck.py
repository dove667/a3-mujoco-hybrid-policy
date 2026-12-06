"""Keep one repeat visual confirmation alongside the anchored-regrasp checks."""

from evaluate_two10_return_anchor_lower_recheck_v2 import (
    ReturnAnchorLowerRecheck,
    ReturnAnchorLowerRecheckHybrid,
)


class CombinedCarryRecheck(ReturnAnchorLowerRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.confirmed_batches = set()
        self.repeat_batches = set()

    def recheck_available(self, observation):
        if super().recheck_available(observation):
            return True
        batch = self.controller.batch_index
        history = self.grip_history
        if (
            batch not in self.confirmed_batches or batch in self.repeat_batches
            or len(history) != history.maxlen
        ):
            return False
        openings = [opening for _, opening, _ in history]
        return (
            all(recorded_batch == batch and 1.0 <= min(pads) <= max(pads) <= 2.2
                for recorded_batch, _, pads in history)
            and max(openings) - min(openings) <= 0.0015
        )

    def check_before_recovery(self, reason, carrying=False):
        batch = self.controller.batch_index
        repeat_requested = self.pending is None and batch in self.used_batches
        result = super().check_before_recovery(reason, carrying)
        if repeat_requested and self.pending is not None:
            self.repeat_batches.add(batch)
            self.log("carry_repeat_confirmation_started")
        return result

    def estimate_with_anchor(self, observation, request):
        was_checking = self.pending is not None
        scene = super().estimate_with_anchor(observation, request)
        if was_checking and self.pending is None:
            self.confirmed_batches.add(self.controller.batch_index)
        return scene


class CombinedCarryRecheckHybrid(ReturnAnchorLowerRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, ReturnAnchorLowerRecheck):
            self.active.controller = CombinedCarryRecheck(context)
            self.active.policy = self.active.controller
