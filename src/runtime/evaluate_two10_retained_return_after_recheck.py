"""Keep a stable gripper command through the source return after a carry recheck."""

from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from evaluate_two10_consistent_hold_recheck import ConsistentHoldRecheck
from instruction_policy import resolve_instruction


class RetainedReturnAfterRecheck(ConsistentHoldRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.start_native_recovery = self.original_recovery
        self.original_recovery = self.recover_with_grip

    def recover_with_grip(self, reason, carrying=False):
        controller = self.controller
        opening = float(controller.opening)
        pads = controller._touch(controller._obs)
        retain = (
            carrying and controller.stage == "TRANSPORT"
            and controller.batch_index in self.used_batches
            and 1.0 <= min(pads) <= max(pads) <= 2.2
        )
        self.start_native_recovery(reason, carrying)
        if retain and controller.stage == "RECOVER_PATH" and controller.opening > opening:
            recovery_opening = float(controller.opening)
            controller.opening = opening
            self.log("retain_rechecked_load_on_source_return", reason=reason,
                     recovery_opening=recovery_opening, retained_opening=opening)


class RetainedReturnHybrid(PrefilledRowAnchor):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            standard = self.active
            standard.close()
            standard.controller = RetainedReturnAfterRecheck(context)
            standard.policy = standard.controller
