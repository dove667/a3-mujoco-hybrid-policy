"""Allow protective clearance over a column whose last release is unconfirmed."""

import math

from loaded_transport_trial import OccupiedBoxTransport


def opened_without_confirmed_release(report):
    if (
        report.get("release_state") != "unknown"
        or report.get("grasp_verified") is not True
        or report.get("count_verified") is not True
    ):
        return False
    opening = report.get("actual_release_opening")
    goal = report.get("release_opening_goal")
    gap = report.get("release_gap_goal_m")
    held_width = report.get("release_actual_width_m")
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (opening, goal, gap, held_width)):
        return False
    return 0. <= opening <= 1. and 0. <= goal <= 1. and opening >= goal - .004 and gap - held_width >= .003


class ReleaseIndependentClearance(OccupiedBoxTransport):
    def unconfirmed_prior_opening(self):
        control = self.control
        operations = control.explicit_packet_adapter.operations
        current = control.batch_index
        column = operations[current]["target_column"]
        if any(operation["target_column"] == column for operation in operations[:current]):
            return None
        opposite = {
            index for index, operation in enumerate(operations)
            if operation["target_column"] != column
        }
        if len(opposite) < 3 or max(opposite) >= current:
            return None

        reports = {row["batch_index"]: row for row in control.batch_reports
                   if row["batch_index"] in opposite}
        if reports.keys() != opposite:
            return None
        unconfirmed = [
            index for index, row in reports.items()
            if row.get("release_state") != "valid"
            or row.get("grasp_verified") is not True
            or row.get("count_verified") is not True
        ]
        if (len(unconfirmed) == 1 and unconfirmed[0] == max(opposite)
                and opened_without_confirmed_release(reports[unconfirmed[0]])):
            return unconfirmed[0]
        return None

    def entering_empty_column(self):
        return super().entering_empty_column() or self.unconfirmed_prior_opening() is not None

    def begin(self, key, position, rotation, target):
        began = super().begin(key, position, rotation, target)
        if began:
            prior = self.unconfirmed_prior_opening()
            if prior is not None:
                self.emit({
                    "event": "protect_column_crossing_after_unconfirmed_release",
                    "batch": key[0],
                    "attempt": key[1],
                    "unconfirmed_release_batch": prior,
                    "motor": int(self.control.total_steps),
                })
        return began
