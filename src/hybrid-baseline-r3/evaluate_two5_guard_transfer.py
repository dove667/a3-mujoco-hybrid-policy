"""Evaluate the guarded source alignment inside the development hybrid."""

from evaluate_development_hybrid import DevelopmentHybrid
from evaluate_two5_source_column_guard import GuardedSourceColumn
from instruction_policy import resolve_instruction


class GuardedSourceHybrid(DevelopmentHybrid):
    def reset(self, context):
        task, column, _ = resolve_instruction(context.task)
        if task == "2x5" and column in (2, 3):
            self.close()
            self.controller = GuardedSourceColumn(context)
            self.policy = self.controller
        else:
            super().reset(context)
