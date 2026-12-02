"""Retain source clearance while ablating the inherited static target correction."""

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_policy import HighPreinsertDiagnostic
from multitarget_policy import configured


class UnrefinedHighPreinsertDiagnostic(HighPreinsertDiagnostic):
    def start(self, observation):
        super().start(observation)
        self.restore_target_refinement()
        self.emit_neural({
            "event": "ablate_public_static_target_refinement",
            "enabled": self.variable_branch,
            "scope": "Remove only the target-refinement act wrapper before the first action",
            "preserved": "Source-view bridge,10mm source preinsert clearance,all models and remaining controller behavior",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(UnrefinedHighPreinsertDiagnostic)
