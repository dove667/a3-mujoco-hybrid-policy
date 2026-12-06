"""Allow one stationary inspection slightly below hover after an anchored regrasp."""

from evaluate_two10_carry_slip_recheck import SLIP_REASON
from evaluate_two10_return_release_anchor import ReturnReleaseAnchor, ReturnReleaseAnchorHybrid


class ReturnAnchorLowerRecheck(ReturnReleaseAnchor):
    def check_before_recovery(self, reason, carrying=False):
        controller = self.controller
        batch = controller.batch_index
        history = self.grip_history
        if (
            reason != SLIP_REASON or not carrying or controller.stage != "TRANSPORT"
            or self.pending is not None or self.hover_z is None
            or batch not in self.anchored_batches or batch in self.used_batches
            or len(history) != history.maxlen
        ):
            return super().check_before_recovery(reason, carrying)

        observation = controller._obs
        height_deficit = self.hover_z - float(observation["observation.eef_pose"][2])
        openings = [opening for _, opening, _ in history]
        stable = all(
            recorded_batch == batch and 1.0 <= min(pads) <= max(pads) <= 2.2
            for recorded_batch, _, pads in history
        ) and max(openings) - min(openings) <= 0.0015
        if not (stable and 0.020 < height_deficit <= 0.030):
            return super().check_before_recovery(reason, carrying)

        original_hover = self.hover_z
        try:
            self.hover_z = original_hover - height_deficit
            result = super().check_before_recovery(reason, carrying)
        finally:
            self.hover_z = original_hover
        if self.pending is not None:
            self.log("return_anchor_lower_recheck", below_hover_mm=1000 * height_deficit)
        return result


class ReturnAnchorLowerRecheckHybrid(ReturnReleaseAnchorHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, ReturnReleaseAnchor):
            self.active.controller = ReturnAnchorLowerRecheck(context)
            self.active.policy = self.active.controller
