"""Test bounded packet separation under the unrefined high-clearance source policy."""

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_target_ablation import UnrefinedHighPreinsertDiagnostic
from multitarget_policy import configured
from packet_placement_spacing import PacketPlacementSpacing


class SpacedPacketDiagnostic(UnrefinedHighPreinsertDiagnostic):
    def restore_packet_spacing(self):
        scope = getattr(self, "packet_spacing_scope", None)
        if scope is not None:
            scope.restore()
            self.packet_spacing_scope = None

    def reset(self, context):
        self.restore_packet_spacing()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.packet_spacing_scope = None
        if self.variable_branch:
            try:
                self.packet_spacing_scope = PacketPlacementSpacing(
                    self.inner.controller, self.emit_neural
                )
            except ValueError as error:
                self.emit_neural({
                    "event": "skip_public_packet_spacing",
                    "reason": str(error),
                })
        self.emit_neural({
            "event": "declare_public_packet_spacing",
            "enabled": self.packet_spacing_scope is not None,
            "maximum_absolute_local_y_m": 0.004,
            "nominal_wall_margin_m": 0.002,
            "input_contract": "Nominal target CAD,own complete empty-target reservations,public target yaw",
        })

    def close(self):
        self.restore_packet_spacing()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SpacedPacketDiagnostic)
