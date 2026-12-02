"""Compare direct aligned grasping with straightening for short groups."""

from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from evaluate_two10_raised_carry_recheck import RaisedCarryRecheck
from instruction_policy import resolve_instruction


class DirectShortGrasp(RaisedCarryRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.original_select = self.controller._select
        self.controller._select = self.select_without_short_push

    def select_without_short_push(self, scene):
        selected = self.original_select(scene)
        controller = self.controller
        if selected and controller.stage == "PUSH_APPROACH" and controller.count <= 2:
            controller.opening = controller._initial_opening
            controller._advance("APPROACH")
            self.log("direct_short_grasp_instead_of_source_push", count=controller.count)
        return selected


class DirectShortGraspHybrid(PrefilledRowAnchor):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            standard = self.active
            standard.close()
            standard.controller = DirectShortGrasp(context)
            standard.policy = standard.controller
