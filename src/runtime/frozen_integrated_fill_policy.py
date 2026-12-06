"""Compose the public-observation development extensions of the frozen release."""

from dual_target_continuation import install_base_geometry_hook
from frozen_first_packet_posture_policy import FrozenFirstPacketPostureDiagnostic
from large_fragment_rim_policy import LargeFragmentRimDiagnostic
from multitarget_policy import configured
from nonempty_spacing_policy import NonemptySpacingDiagnostic


class FrozenIntegratedFillDiagnostic(
    NonemptySpacingDiagnostic,
    FrozenFirstPacketPostureDiagnostic,
    LargeFragmentRimDiagnostic,
):
    """Share startup and cleanup across the target and source extensions."""


def make_candidate():
    install_base_geometry_hook()
    return configured(FrozenIntegratedFillDiagnostic)
