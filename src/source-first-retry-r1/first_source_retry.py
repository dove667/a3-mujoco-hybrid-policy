"""Change windows after a completed empty visual attempt and safe retreat."""
from overlapping_source_retry import OverlappingSourceRetryWindows


class FirstSourceRetryWindows(OverlappingSourceRetryWindows):
    minimum_failed_attempts = 1
