"""Use public inventory to choose single-column or distributed transfers."""

import json

from evaluate_planned_source_inset import FirstPlacementInset
from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from instruction_policy import COLUMN


class SourceWindowTransfer(FirstPlacementInset):
    def select_groups(self):
        super().select_groups()
        print(json.dumps({
            "event": "select_distributed_source_windows",
            "groups": [{"column": group["column"], "start": group["start"]} for group in self.plan],
        }), flush=True)


class ResearchHybridSourceWindows(PrefilledRowAnchor):
    def reset(self, context):
        self.context = context
        instruction = " ".join(context.task.casefold().split())
        self.try_full_column = "available source columns" in instruction and not COLUMN.search(instruction)
        if instruction.startswith("transfer 10 available cookies"):
            self.start_window_transfer()
        else:
            super().reset(context)

    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = SourceWindowTransfer(output=None, active_view=True)
        self.active.reset(self.context)

    @property
    def policy(self):
        if isinstance(self.active, SourceWindowTransfer):
            return self.active
        return super().policy

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.try_full_column:
            self.try_full_column = False
            if self.active.selection_failed:
                self.start_window_transfer()
                return super().act(observation, task)
        return action
