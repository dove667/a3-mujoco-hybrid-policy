"""Combine the frozen neural payload estimator with bounded packet separation."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from packet_placement_spacing import PacketPlacementSpacing
from variable_payload_policy import VariablePayloadDiagnostic


class JointPayloadSpacingDiagnostic(VariablePayloadDiagnostic):
    def restore_joint_spacing(self):
        helper = getattr(self, "joint_spacing", None)
        if helper is not None:
            helper.restore()
            self.joint_spacing = None

    def reset(self, context):
        self.restore_joint_spacing()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.joint_spacing = None
        if self.variable_branch:
            try:
                self.joint_spacing = PacketPlacementSpacing(
                    self.inner.controller, self.emit_neural
                )
            except ValueError as error:
                self.emit_neural({"event": "skip_joint_packet_spacing", "reason": str(error)})
        self.emit_neural({
            "event": "declare_joint_payload_spacing",
            "enabled": self.joint_spacing is not None,
            "scope": "Frozen full-neural payload pose plus existing CAD-bounded spacing",
            "unchanged": "All weights,thresholds and constituent algorithms;no singleton angle override",
        })

    def close(self):
        self.restore_joint_spacing()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(JointPayloadSpacingDiagnostic)
