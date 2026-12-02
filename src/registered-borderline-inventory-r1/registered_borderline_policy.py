"""Use the existing one-slot inventory rescue with the frozen registered posture actor."""

from borderline_inventory_policy_r2 import BorderlineInventoryDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control


class RegisteredBorderlineDiagnostic(RegisteredPostureDiagnostic, BorderlineInventoryDiagnostic):
    """Share the source and target execution path with the control after startup."""


def make_candidate():
    install_base_geometry_hook()
    return configured(RegisteredBorderlineDiagnostic)
