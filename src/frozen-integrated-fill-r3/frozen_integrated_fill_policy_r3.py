"""Compose the native-validated occupied-lane transport margin with the candidate."""

from consistent_rim_transport_policy import ConsistentRimTransport12
from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r2 import FrozenIntegratedSmallRimDiagnostic
from multitarget_policy import configured


class FrozenIntegratedTransportDiagnostic(ConsistentRimTransport12, FrozenIntegratedSmallRimDiagnostic):
    """Install carry clearance after inherited perception and packet planner startup."""


def make_candidate():
    install_base_geometry_hook()
    return configured(FrozenIntegratedTransportDiagnostic)
