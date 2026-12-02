"""Extend the frozen small-source candidate with a distinct large-target route."""

import whole_packet_policy as whole
from dual_target_continuation import install_base_geometry_hook
from large_sparse_complete_plan import choose_large_sparse_complete_plan
from multitarget_policy import configured
from sparse_complete_policy import SparseCompleteDiagnostic
from sparse_complete_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class LargeSparseCompleteDiagnostic(SparseCompleteDiagnostic):
    def start(self, observation):
        original = whole.choose_whole_operations
        enabled = False

        def choose(control, presence, scene, emit=None):
            nonlocal enabled
            operations, reason = original(control, presence, scene, emit)
            if operations is not None or reason != "complete_fixed_packet_plan_available":
                return operations, reason
            operations, candidate_reason = choose_large_sparse_complete_plan(control, presence, scene)
            if operations is None:
                return None, reason
            enabled = True
            return operations, candidate_reason

        whole.choose_whole_operations = choose
        try:
            super().start(observation)
        finally:
            whole.choose_whole_operations = original
        self.emit_neural({
            "event": "declare_large_sparse_complete_source_route", "enabled": enabled,
            "scope": "Single public emptycap20,atleast16absent source slots,four confident complete-five packets",
            "unchanged": "Parent small/dense/nonempty/dual/fragment routes and all model weights",
            "algorithm_change": "Route this large full-packet inventory through existing explicit packet control",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(LargeSparseCompleteDiagnostic)
