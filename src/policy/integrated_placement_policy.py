"""Compose the stage-specific placement changes on the development controller."""

from dual_target_continuation import install_base_geometry_hook
from first_descent_contact_trial import FirstDescentContactTrial
from multitarget_policy import configured
from opposite_column_clearance import OppositeColumnClearancePolicy
from pitch_gated_target_yaw import PitchGatedTargetYaw


class IntegratedPlacementPolicy(
    OppositeColumnClearancePolicy,
    FirstDescentContactTrial,
    PitchGatedTargetYaw,
):
    """Restore the outer placement hook before restoring the yaw hook."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedPlacementPolicy)
