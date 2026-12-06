"""Extend the integrated candidate with the validated small-fragment rim branch."""

from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy import FrozenIntegratedFillDiagnostic
from multitarget_policy import configured
from small_fragment_rim_policy import SmallFragmentRimDiagnostic


class FrozenIntegratedSmallRimDiagnostic(FrozenIntegratedFillDiagnostic, SmallFragmentRimDiagnostic):
    """Reuse both empty-box rim handlers with the existing nonempty route."""


def make_candidate():
    install_base_geometry_hook()
    return configured(FrozenIntegratedSmallRimDiagnostic)
