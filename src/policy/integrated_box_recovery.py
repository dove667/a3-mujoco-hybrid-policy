"""Compose small-box cross-column recovery with the integrated large-box policy."""

from cross_column_target_assignment import CrossColumnTargetAssignment
from disjoint_source_observation_retry import SourceObservationRetry as DisjointSourceObservationRetry
from dual_target_continuation import install_base_geometry_hook
from integrated_sparse_tail_recovery import IntegratedSparseTailRecovery
from multitarget_policy import configured
from source_observation_trial import MeasuredSourceRetry


class MeasuredDisjointSourceRetry(MeasuredSourceRetry, DisjointSourceObservationRetry):
    """Reuse empty-retreat handling with the disjoint small-box window ranking."""


class IntegratedBoxRecovery(CrossColumnTargetAssignment, IntegratedSparseTailRecovery):
    """Select the small-box recovery from the active public packet plan."""

    def terminal_gap_enabled(self, control):
        return control is self.small_target_swap_control

    def make_observation_retry(self, helper):
        if self.terminal_gap_enabled(helper.control):
            return MeasuredDisjointSourceRetry(helper, self.emit_neural)
        return super().make_observation_retry(helper)


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedBoxRecovery)
