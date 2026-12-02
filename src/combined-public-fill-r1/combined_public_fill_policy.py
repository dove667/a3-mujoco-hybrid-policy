"""Combine independently tested public-feedback components under one filling instruction."""

from calibrated_source_policy import ConservativePostureDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_target_policy_r2 import NonemptyTargetDiagnostic
from single_target_payload_policy_r2 import SingleTargetPayloadDiagnostic


class CombinedPublicFillDiagnostic(
    NonemptyTargetDiagnostic, ConservativePostureDiagnostic, SingleTargetPayloadDiagnostic
):
    """Preserve inherited empty-dual routing and refine single-target execution."""


def make_candidate():
    install_base_geometry_hook()
    return configured(CombinedPublicFillDiagnostic)
