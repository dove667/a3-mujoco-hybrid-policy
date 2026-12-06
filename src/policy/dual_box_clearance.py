"""Combine the supported first-packet inset and final spare-box correction."""

from dual_first_visible_rim import DualFirstVisibleRim
from dual_spare_reference import DualSpareReference
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured


class DualBoxClearance(DualFirstVisibleRim, DualSpareReference):
    """Apply the two placement corrections through their own batch checks."""


def make_candidate():
    install_base_geometry_hook()
    return configured(DualBoxClearance)
