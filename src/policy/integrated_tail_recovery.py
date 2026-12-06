"""Compose source-tail recovery with the integrated contact policy."""

from deferred_source_trial import DeferredSourceTrial
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from small_contact_upright_route import SmallContactUprightRoute


class IntegratedTailRecovery(SmallContactUprightRoute, DeferredSourceTrial):
    """Keep the integrated source and placement hooks ahead of shared geometry."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedTailRecovery)
