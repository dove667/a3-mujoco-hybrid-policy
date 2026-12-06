"""Add the public dual-box rim fit to the integrated placement policy."""

from dual_rim_trial import DualRimTrial
from dual_target_continuation import install_base_geometry_hook
from integrated_placement_policy import IntegratedPlacementPolicy
from multitarget_policy import configured


class IntegratedRimPlacementPolicy(DualRimTrial, IntegratedPlacementPolicy):
    """Fit the dual-box rim after the inherited route has been initialized."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedRimPlacementPolicy)
