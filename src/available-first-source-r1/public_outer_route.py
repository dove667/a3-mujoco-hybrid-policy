"""Use the existing public visual controller for an RGB-selected outer source."""

from available_first_policy import make_candidate as make_available_candidate
from evaluate_research_hybrid import StandardHybrid
from evaluate_two10_short_batch_upright import ShortBatchUpright
from instruction_policy import resolve_instruction

ORIGINAL_STANDARD_RESET = StandardHybrid.reset


def reset_with_public_outer_route(self, context):
    task, column, _ = resolve_instruction(context.task)
    if task == '2x10' and column in (1, 4):
        self.close()
        self.controller = ShortBatchUpright(context)
        self.policy = self.controller
        return
    ORIGINAL_STANDARD_RESET(self, context)


def make_candidate():
    StandardHybrid.reset = reset_with_public_outer_route
    return make_available_candidate()
