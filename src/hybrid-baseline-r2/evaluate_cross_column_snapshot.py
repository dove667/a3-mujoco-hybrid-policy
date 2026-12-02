"""Combine tested source alignment and release changes in the development hybrid."""

from evaluate_two10_opening_stall import DetectOpeningStall
from evaluate_two5_guard_transfer import GuardedSourceHybrid
from instruction_policy import resolve_instruction


class CrossColumnSnapshot(GuardedSourceHybrid):
    def reset(self, context):
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            self.close()
            self.controller = DetectOpeningStall(context)
            self.policy = self.controller
        else:
            super().reset(context)
