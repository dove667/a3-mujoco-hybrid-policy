"""Compare a higher preinsertion view under the unchanged public source-view bridge."""

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_scope import HighPreinsertScope
from multitarget_policy import configured
from source_view_bridge_policy import SourceViewBridgeDiagnostic


class HighPreinsertDiagnostic(SourceViewBridgeDiagnostic):
    def restore_high_preinsert(self):
        scope = getattr(self, "high_preinsert_scope", None)
        if scope is not None:
            scope.restore()
            self.high_preinsert_scope = None

    def reset(self, context):
        self.restore_high_preinsert()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch:
            self.high_preinsert_scope = HighPreinsertScope(
                self.inner.controller, self.emit_neural, clearance=0.01
            )
        self.emit_neural({
            "event": "declare_public_high_preinsert",
            "enabled": self.variable_branch, "additional_world_z_m": 0.01,
            "scope": "Exact preinsert servo targets in ALIGN_APPROACH/LOCAL_ALIGN/ALIGN_RETURN only",
            "unchanged": "Source/target plans, opening, descent, force/width/trial checks and all model weights",
        })

    def close(self):
        self.restore_high_preinsert()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(HighPreinsertDiagnostic)
