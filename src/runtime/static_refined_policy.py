"""Integrate public static-target refinement into the variable-packet controller."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from target_refinement_scope import TargetRefinementScope
from whole_packet_policy import WholePacketDiagnostic
from whole_packet_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class StaticRefinedDiagnostic(WholePacketDiagnostic):
    def restore_target_refinement(self):
        scope = getattr(self, "target_refinement_scope", None)
        if scope is not None:
            scope.restore()
            self.target_refinement_scope = None

    def reset(self, context):
        self.restore_target_refinement()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch:
            self.target_refinement_scope = TargetRefinementScope(
                self.inner.controller, self.emit_neural
            )
        self.emit_neural(
            {
                "event": "declare_public_static_target_refinement",
                "enabled": self.variable_branch,
                "scope": "After completed preplacement view, refine one pending placement goal per packet",
                "input_contract": "Public visual target pose candidates and own controller history",
            }
        )

    def close(self):
        self.restore_target_refinement()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(StaticRefinedDiagnostic)
