"""Compose the independently validated placement and loaded-transfer guards."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from gap_window_trial import SlowGapPlacementTrial
from integrated_rim_placement_policy import IntegratedRimPlacementPolicy
from loaded_transport_trial import LoadedTransportTrial
from multitarget_policy import configured
from release_independent_clearance import ReleaseIndependentClearance


def starts_in_shared_near_source_segment(presence, first_packet):
    """Recognize a first five-piece pick from the near side of a repeated gap."""
    presence = np.asarray(presence, dtype=float)
    if presence.shape != (80,) or not np.isfinite(presence).all() or len(first_packet) != 5:
        return False
    first = int(first_packet[0])
    column, start = divmod(first, 20)
    if not 0 <= column < 4 or start > 15 or list(first_packet) != list(range(first, first + 5)):
        return False

    def has_gap_after_near_pick(scores):
        boundaries = np.flatnonzero(np.diff(np.r_[False, scores >= .95, False]))
        if len(boundaries) < 4:
            return False
        near_start, near_end, far_start, far_end = boundaries[:4]
        return (near_start <= start and start + 5 <= near_end
                and far_start - near_end >= 2 and far_end - far_start >= 5
                and np.all(scores[near_end:far_start] <= .05))

    columns = [has_gap_after_near_pick(row) for row in presence.reshape(4, 20)]
    return columns[column] and sum(columns) >= 3


class IntegratedJointPlacementPolicy(
    SlowGapPlacementTrial,
    LoadedTransportTrial,
    IntegratedRimPlacementPolicy,
):
    """Install the loaded servo before the outer placement descent limiter."""

    transport_type = ReleaseIndependentClearance
    slow_only_replaced_gap_batch = True

    def start(self, observation):
        self.slow_only_replaced_gap_batch = True
        super().start(observation)
        control = self.placement_control
        geometry = self.variable_geometry_helper
        if control is None or geometry is None or geometry.control is not control:
            return
        first = control.explicit_packet_adapter.operations[0]["source"]["indices"]
        if starts_in_shared_near_source_segment(geometry.presence, first):
            self.slow_only_replaced_gap_batch = False
            self.emit_neural({
                "event": "select_descent_profile_from_repeated_source_gap",
                "first_packet": [int(slot) for slot in first],
            })

    def restore_late_contact_recovery(self):
        # An anchor first discovered during act installs the contact servo
        # outside the start-time transport and descent wrappers.
        recovery = self.first_descent_recovery
        if recovery is not None and recovery.control._servo is recovery.wrapper:
            self.restore_first_descent_recovery()

    def reset(self, context):
        self.restore_late_contact_recovery()
        super().reset(context)

    def close(self):
        self.restore_late_contact_recovery()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedJointPlacementPolicy)
