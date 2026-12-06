"""Compose inner-column placement and outer-column transport for the 2×5 route."""

from evaluate_integrated_bounded_first_row import IntegratedBoundedFirstRow
from evaluate_two5_outer_empty_return_speed import EmptyReturnSpeed
from evaluate_two5_outer_high_traverse import HighLoadedTraverse
from evaluate_two5_refit_carry_recheck import RefitCarryRecheckHybrid
from instruction_policy import resolve_instruction


class IntegratedRowAndTraverse(IntegratedBoundedFirstRow):
    def reset(self, context):
        super().reset(context)
        if not isinstance(self.active, RefitCarryRecheckHybrid):
            return
        task, column, _ = resolve_instruction(context.task)
        if task != "2x5" or column != 4:
            return

        search = getattr(self.active, "view_search", None)
        if search is None:
            search = self.active.controller.policy.active
        controller = search.controller
        controller._servo = EmptyReturnSpeed(controller)
        controller._servo = HighLoadedTraverse(controller)
