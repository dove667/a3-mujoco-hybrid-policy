"""Expose the observed-source set-down and verified release paths together."""

from evaluate_joint_verified_release import IntegratedVerifiedRelease
from evaluate_two5_source_referenced_seat import IntegratedSourceReferencedSeat


class IntegratedSourceAndRelease(IntegratedVerifiedRelease, IntegratedSourceReferencedSeat):
    """Compose both task paths through their cooperative initialization."""
