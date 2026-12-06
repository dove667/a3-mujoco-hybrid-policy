"""Combine first-placement row correction with the lift attitude reference."""

from evaluate_two5_first_row_anchor import FirstRowAnchor
from evaluate_two5_lift_attitude_reference import LiftAttitudeReference
from evaluate_two5_source_column_guard import GuardedSourceColumn


class RowAndLift(FirstRowAnchor):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, GuardedSourceColumn):
            self.close()
            self.controller = LiftAttitudeReference(context)
            self.policy = self.controller
