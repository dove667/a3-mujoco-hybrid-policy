"""Recheck a slip report when the first load is already high and stable."""

from evaluate_two5_lift_attitude_reference import LiftAttitudeReference
from evaluate_two5_row_and_lift import RowAndLift


class FirstCarryRecheck(LiftAttitudeReference):
    def recheck_batch(self, batch):
        return batch == 0 or super().recheck_batch(batch)


class FirstCarryConfirmation(RowAndLift):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, LiftAttitudeReference):
            self.close()
            self.controller = FirstCarryRecheck(context)
            self.policy = self.controller
