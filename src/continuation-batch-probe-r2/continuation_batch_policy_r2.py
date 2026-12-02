"""Test a second guarded continuation after the preceding probe released cleanly."""

import numpy as np

from continuation_gap_policy import ContinuationGapDiagnostic, configured, install_base_geometry_hook
from continuation_gap_probe import ContinuationGapProbe
from source_alignment_telemetry_policy import SourceAlignmentTelemetryDiagnostic


def verified_public_flag(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


class ContinuationBatchProbe(ContinuationGapProbe):
    def __init__(self, controller, emit):
        super().__init__(controller, emit)
        self.probed_attempts = []

    def can_repeat(self):
        if len(self.probed_attempts) != 1:
            return False
        previous_batch, previous_attempt = self.probed_attempts[0]
        control = self.control
        return control.batch_index == previous_batch + 1 and any(
            report["batch_index"] == previous_batch
            and report.get("attempt") == previous_attempt
            and report.get("alignment_mode") == "bounded_public_continuation_probe"
            and verified_public_flag(report.get("grasp_verified"))
            and verified_public_flag(report.get("count_verified"))
            and report.get("release_state") == "valid"
            and verified_public_flag(report.get("bilateral_contact_cleared"))
            for report in control.batch_reports
        )

    def request(self, observation, scene):
        eligible = not self.probed_attempts or self.can_repeat()
        self.used = not eligible
        result = super().request(observation, scene)
        if eligible and self.used:
            control = self.control
            self.probed_attempts.append((control.batch_index, control.current_report["attempt"]))
        return result


class ContinuationBatchDiagnostic(ContinuationGapDiagnostic, SourceAlignmentTelemetryDiagnostic):
    def start(self, observation):
        super().start(observation)
        if self.continuation_probe is not None:
            self.restore_continuation_probe()
            self.continuation_probe = ContinuationBatchProbe(self.inner.controller, self.emit_neural)


def make_candidate():
    install_base_geometry_hook()
    return configured(ContinuationBatchDiagnostic)
