"""Combine source recovery for variable packets and repeated fixed-packet failures."""

from corroborated_final_source import CorroboratedFinalSource
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from repeated_source_alignment_recovery import RepeatedSourceAlignmentRecovery


class IntegratedFinalSourceRecovery(CorroboratedFinalSource, RepeatedSourceAlignmentRecovery):
    """Share public perception, the placement ledger and the native controller."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedFinalSourceRecovery)
