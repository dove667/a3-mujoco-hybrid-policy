"""Use the checked side-clearance adjustment in the integrated policy."""

from evaluate_integrated_carry_release import IntegratedCarryRelease
from evaluate_two5_first_descent_clearance import FirstDescentClearance
from evaluate_two5_refit_carry_recheck import RefitCarryRecheck


class IntegratedSideClearance(IntegratedCarryRelease):
    def reset(self, context):
        super().reset(context)
        original = getattr(self.active, "controller", None)
        if isinstance(original, RefitCarryRecheck):
            self.active.close()
            self.active.controller = FirstDescentClearance(context, lambda: self.active.initial_y)
            self.active.policy = self.active.controller
