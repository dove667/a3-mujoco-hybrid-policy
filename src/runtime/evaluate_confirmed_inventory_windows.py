"""Use the active source views for an instruction without a fixed column."""

from evaluate_integrated_with_source_windows import IntegratedWithSourceWindows
from instruction_policy import COLUMN


class IntegratedConfirmedInventoryWindows(IntegratedWithSourceWindows):
    def reset(self, context):
        instruction = " ".join(context.task.casefold().split())
        if "available source columns" in instruction and not COLUMN.search(instruction):
            self.context = context
            self.start_window_transfer()
        else:
            super().reset(context)
