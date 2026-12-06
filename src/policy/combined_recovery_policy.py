"""Combine the existing RGB-grounded recovery components on one controller."""

from admitted_source_trial import AdmittedSourceTrial
from dual_first_clearance_trial import DualFirstClearanceTrial
from dual_target_continuation import install_base_geometry_hook
from final_sparse_singleton_trial import FinalSparseSingletonTrial
from multitarget_policy import configured
from singleton_prefill_trial import SingletonPrefillTrial
from source_observation_trial import SourceObservationTrial
from target_yaw_trial import TargetYawTrial


class CombinedRecoveryPolicy(
    AdmittedSourceTrial,
    FinalSparseSingletonTrial,
    SingletonPrefillTrial,
    SourceObservationTrial,
    DualFirstClearanceTrial,
    TargetYawTrial,
):
    """Install the original hooks in a cooperative sequence.

    The small- and large-box posture refreshes have distinct method and state
    names. The two placement wrappers require disjoint public target routes.
    """


def make_candidate():
    install_base_geometry_hook()
    return configured(CombinedRecoveryPolicy)
