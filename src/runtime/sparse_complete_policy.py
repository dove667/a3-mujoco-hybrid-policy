"""Test existing explicit source control on non-dense complete-five small-box plans."""

import whole_packet_policy as whole
from combined_public_fill_policy import CombinedPublicFillDiagnostic
from combined_public_fill_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from sparse_complete_plan import choose_sparse_complete_plan

__all__ = ["make_candidate", "make_control"]


class SparseCompleteDiagnostic(CombinedPublicFillDiagnostic):
    def start(self, observation):
        original = whole.choose_whole_operations
        enabled = False

        def choose(control, presence, scene, emit=None):
            nonlocal enabled
            operations, reason = original(control, presence, scene, emit)
            if operations is not None or reason != "complete_fixed_packet_plan_available":
                return operations, reason
            operations, candidate_reason = choose_sparse_complete_plan(control, presence, scene)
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
            "event": "declare_sparse_complete_source_route", "enabled": enabled,
            "scope": "Single confidently empty small target,atleast16confident absent source slots,complete public five-packet inventory",
            "unchanged": "All model weights and existing explicit-controller source/contact/payload/posture guards",
            "algorithm_change": "Existing explicit packet controller now handles this previously standard-source branch",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseCompleteDiagnostic)
