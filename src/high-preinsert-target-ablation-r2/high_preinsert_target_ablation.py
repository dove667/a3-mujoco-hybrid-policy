"""Omit target refinement before the outer source-view wrapper is installed."""

import static_refined_policy
from dual_target_continuation import install_base_geometry_hook
from high_preinsert_policy import HighPreinsertDiagnostic
from multitarget_policy import configured


def omit_target_refinement(control, emit):
    return None


class UnrefinedHighPreinsertDiagnostic(HighPreinsertDiagnostic):
    def start(self, observation):
        original = static_refined_policy.TargetRefinementScope
        static_refined_policy.TargetRefinementScope = omit_target_refinement
        try:
            super().start(observation)
        finally:
            if static_refined_policy.TargetRefinementScope is not omit_target_refinement:
                raise ValueError("Target scope factory changed during isolated startup")
            static_refined_policy.TargetRefinementScope = original
        self.emit_neural({
            "event": "ablate_public_static_target_refinement",
            "enabled": self.variable_branch,
            "scope": "Omit target wrapper at construction,before installing outer source-view bridge",
            "preserved": "Source-view bridge,10mm preinsert clearance,all models and remaining controller behavior",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(UnrefinedHighPreinsertDiagnostic)
