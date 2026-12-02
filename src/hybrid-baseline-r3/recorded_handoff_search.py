"""Evaluate calibrated sensing handoff with the unchanged six-attempt search."""

from calibrated_neural_held_pose import CalibratedNeuralHeldPose
from recorded_contact_search import RecordedContactSearch


class RecordedHandoffSearch(RecordedContactSearch):
    held_pose_factory = CalibratedNeuralHeldPose


class HandoffDiagnosticPrefix(RecordedHandoffSearch):
    @property
    def finished(self):
        return super().finished or len(self.executed_actions) >= 220

    @property
    def trace(self):
        return super().trace + [{"event": "diagnostic_prefix_only",
            "scope": "calibrated sensing handoff, at most220 actions; excluded from task-pass statistics"}]


class UncalibratedDiagnosticPrefix(RecordedContactSearch):
    @property
    def finished(self):
        return super().finished or len(self.executed_actions) >= 220

    @property
    def trace(self):
        return super().trace + [{"event": "diagnostic_prefix_only",
            "scope": "original sensing behavior with refactored source, at most220 actions; excluded from task-pass statistics"}]
