"""Keep alignment measurements in the continuation development rollouts."""

from continuation_gap_policy import ContinuationGapDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_alignment_telemetry_policy import SourceAlignmentTelemetryDiagnostic


class InstrumentedContinuationGapDiagnostic(
    ContinuationGapDiagnostic, SourceAlignmentTelemetryDiagnostic,
):
    """Install and unwind both instance hooks through the policy lifecycle."""


def make_candidate():
    install_base_geometry_hook()
    return configured(InstrumentedContinuationGapDiagnostic)
