"""Restore public source-view planning for explicit-packet transfers."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_source_view_bridge import PublicSourceViewBridge
from static_refined_policy import StaticRefinedDiagnostic


class SourceViewBridgeDiagnostic(StaticRefinedDiagnostic):
    def restore_source_view_bridge(self):
        bridge = getattr(self, "source_view_bridge", None)
        if bridge is not None:
            bridge.restore()
            self.source_view_bridge = None

    def reset(self, context):
        self.restore_source_view_bridge()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch:
            self.source_view_bridge = PublicSourceViewBridge(
                self.inner.controller, self.inner.vision, self.emit_neural
            )
        self.emit_neural({
            "event": "declare_public_source_view_bridge",
            "enabled": self.variable_branch,
            "scope": "Explicit packet SELECT/SOURCE_OBSERVE only, current source plan missing, public empty-hand evidence",
            "input_contract": "Reuse existing public RGB/kinematics/nominal-CAD view planner; no task ID or simulator state",
        })

    def close(self):
        self.restore_source_view_bridge()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceViewBridgeDiagnostic)
