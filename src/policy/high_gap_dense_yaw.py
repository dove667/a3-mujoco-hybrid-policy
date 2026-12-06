"""Combine the initial dense-source yaw gate with verified high source approaches."""

from dense_upright_target_yaw import DenseUprightTargetYaw
from dual_target_continuation import install_base_geometry_hook
from high_gap_return import HighGapReturn
from multitarget_policy import configured


class HighGapDenseYaw(DenseUprightTargetYaw, HighGapReturn):
    """Apply both recovery components through their cooperative lifecycle hooks."""


def make_candidate():
    install_base_geometry_hook()
    return configured(HighGapDenseYaw)
