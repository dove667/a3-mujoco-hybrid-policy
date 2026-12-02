"""Compose the tactile retreat and observed occupancy corrections."""

from evaluate_integrated_carry_release import CombinedTwo10ReleaseHybrid
from evaluate_two10_reference_seat_v4 import ReferenceSeat as PriorReferenceSeat
from evaluate_two10_reference_seat_v5 import ReferenceSeat as TactileReferenceSeat
from evaluate_two10_release_occupancy import IntegratedReleaseOccupancy


class IntegratedVerifiedRelease(IntegratedReleaseOccupancy):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active, CombinedTwo10ReleaseHybrid):
            standard = self.active.active
            if isinstance(standard.controller, PriorReferenceSeat):
                standard.controller = TactileReferenceSeat(context)
                standard.policy = standard.controller
