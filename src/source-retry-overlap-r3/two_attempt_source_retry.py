"""Use two genuine empty visual failures while preserving the overlap retry gates."""

from overlapping_source_retry import OverlappingSourceRetryWindows


class TwoAttemptSourceRetryWindows(OverlappingSourceRetryWindows):
    minimum_failed_attempts = 2
