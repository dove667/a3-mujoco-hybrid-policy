"""Preserve an unchanged grip while returning after an uncertain transport alarm."""

from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from evaluate_two10_carry_slip_recheck import SLIP_REASON
from evaluate_two10_direct_short_grasp import DirectShortGrasp
from instruction_policy import resolve_instruction


class RetainedTransportReturn(DirectShortGrasp):
    def __init__(self, context):
        super().__init__(context)
        self.early_returns = set()

    def recover_with_grip(self, reason, carrying=False):
        controller = self.controller
        batch = controller.batch_index
        opening_command = float(controller.opening)
        history = self.grip_history
        stable = (
            len(history) == history.maxlen
            and all(index == batch and 1.0 <= min(pads) <= max(pads) <= 2.2 for index, _, pads in history)
            and max(opening for _, opening, _ in history) - min(opening for _, opening, _ in history) <= 0.0015
        )
        preserve = (
            carrying and reason == SLIP_REASON and controller.stage == "TRANSPORT" and stable
            and batch not in self.used_batches and batch not in self.early_returns
        )
        super().recover_with_grip(reason, carrying)
        if preserve and controller.stage == "RECOVER_PATH" and controller.opening > opening_command:
            self.early_returns.add(batch)
            recovery_opening = float(controller.opening)
            controller.opening = opening_command
            self.log("retain_transport_return_grip", recovery_opening=recovery_opening,
                     retained_opening=opening_command)


class RetainedTransportReturnHybrid(PrefilledRowAnchor):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            standard = self.active
            standard.close()
            standard.controller = RetainedTransportReturn(context)
            standard.policy = standard.controller
