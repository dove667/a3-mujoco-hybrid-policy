"""Compose the validated placement and source-route experiments."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from integrated_joint_placement_policy import IntegratedJointPlacementPolicy
from integrated_sparse_placement_policy import IntegratedSparsePlacementPolicy
from multitarget_policy import configured
from terminal_packet_split import TerminalPacketSplitPolicy


class IntegratedDevelopmentPolicy(IntegratedSparsePlacementPolicy, IntegratedJointPlacementPolicy):
    """Apply sparse hooks outside loaded transport and gap-descent hooks."""

    review_small_singletons = True


class IntegratedMissingColumnPolicy(TerminalPacketSplitPolicy, IntegratedDevelopmentPolicy):
    """Enable the reviewed source retry only in a large box with a missing source column."""

    missing_source_column = False

    def start(self, observation):
        self.missing_source_column = False
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None or len(geometry.control.slots) != 20:
            return
        initial = next((row["probability"] for row in self.events
                        if row.get("event") == "initial_rgb_source_occupancy"), None)
        presence = np.asarray(initial, dtype=float)
        if presence.shape == (80,) and np.isfinite(presence).all():
            self.missing_source_column = bool(np.any(presence.reshape(4, 20).max(axis=1) <= .05))

    def prefer_upright_neighbor(self, event):
        return super().prefer_upright_neighbor(event) if self.missing_source_column else event

    def allows_final_packet_review(self):
        return self.missing_source_column


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedMissingColumnPolicy)
