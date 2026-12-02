"""Collect enumerated late residual outcomes using the same supervised parent."""

import os

import large_upright_policy
import unified_visual_capacity_policy

from late_placement_policy import ZeroLatePlacementDiagnostic


class ForcedLatePlacementDiagnostic(ZeroLatePlacementDiagnostic):
    forced_action = 0
    selected_batch = 0

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.late_placement_offset is not None:
            self.late_placement_offset.choose = self.choose_for_collection

    def choose_for_collection(self, features):
        control = self.late_placement_offset.control
        return {
            "action": self.forced_action
            if control.batch_index == self.selected_batch
            else 0,
            "collection_selected_batch": self.selected_batch,
            "decision_source": "enumerated_bounded_action",
        }


def make_forced():
    action = int(os.environ["A3_STABLE_PLACEMENT_ACTION"])
    batch = int(os.environ["A3_STABLE_PLACEMENT_BATCH"])
    if action not in range(5) or batch not in range(4):
        raise ValueError("Invalid residual choice or public operation ordinal")
    ForcedLatePlacementDiagnostic.forced_action = action
    ForcedLatePlacementDiagnostic.selected_batch = batch
    unified_visual_capacity_policy.UNIFIED_PROMPT = "Fill in the box"
    return large_upright_policy.make_policy(ForcedLatePlacementDiagnostic)
