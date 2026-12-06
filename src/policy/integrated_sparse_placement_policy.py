"""Compose small-box wall clearance, sparse terminal transport, and rim placement."""

from dual_target_continuation import install_base_geometry_hook
from integrated_rim_placement_policy import IntegratedRimPlacementPolicy
from multitarget_policy import configured
from small_box_wall_clearance import SmallBoxWallClearance
from sparse_terminal_joint_bridge import SparseTerminalJointPolicy


class IntegratedSparsePlacementPolicy(
    SmallBoxWallClearance, SparseTerminalJointPolicy, IntegratedRimPlacementPolicy,
):
    """Restore the later wall servo before the inherited placement hooks."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedSparsePlacementPolicy)
