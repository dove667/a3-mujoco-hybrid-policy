"""Apply the tested empty-return speedup to the refit policy's outer route."""

from evaluate_two5_outer_empty_return_speed import EmptyReturnSpeed
from evaluate_two5_refit_carry_recheck import RefitCarryRecheckHybrid
from instruction_policy import resolve_instruction


class RefitOuterReturnHybrid(RefitCarryRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task != "2x5" or column != 4:
            return
        view_search = getattr(self, "view_search", None)
        if view_search is None:
            view_search = getattr(getattr(self.controller, "policy", None), "active", None)
        controller = getattr(view_search, "controller", None)
        if controller is not None:
            controller._servo = EmptyReturnSpeed(controller)
