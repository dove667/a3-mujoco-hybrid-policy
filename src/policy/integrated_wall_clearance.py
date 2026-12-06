"""Combine standard large-box and dual-box placement with source recovery."""

from dual_spare_metric_clearance import DualSpareMetricClearance
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from standard_first_wall_clearance import StandardFirstWallClearance


class IntegratedWallClearance(StandardFirstWallClearance, DualSpareMetricClearance):
    """Use the common public perception and controller lifecycle for both routes."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedWallClearance)
