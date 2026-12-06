"""Share one task entry point for fresh source alignment and tactile release."""

from evaluate_two10_reference_seat_v4 import IntegratedReferenceSeat
from evaluate_two5_reversing_cached_gap import IntegratedReversingCachedGap


class IntegratedPublicFeedback(IntegratedReferenceSeat, IntegratedReversingCachedGap):
    """Apply each verified feedback change only in its native task branch."""
