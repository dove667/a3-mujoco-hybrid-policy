"""Retain static target refinement while testing nominal packet separation."""

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_policy import HighPreinsertDiagnostic
from multitarget_policy import configured
from packet_placement_spacing import PacketPlacementSpacing
from packet_spacing_policy import SpacedPacketDiagnostic


class RefinedSpacingDiagnostic(SpacedPacketDiagnostic):
    def start(self, observation):
        # Initialize the refined parent directly; reuse spacing reset/close.
        HighPreinsertDiagnostic.start(self, observation)
        self.packet_spacing_scope = None
        if self.variable_branch:
            try:
                self.packet_spacing_scope = PacketPlacementSpacing(
                    self.inner.controller, self.emit_neural
                )
            except ValueError as error:
                self.emit_neural({"event": "skip_public_packet_spacing", "reason": str(error)})
        self.emit_neural({
            "event": "declare_refined_public_packet_spacing",
            "enabled": self.packet_spacing_scope is not None,
            "static_target_refinement": True,
            "scope": "Same nominal CAD spread,retain parent target correction",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(RefinedSpacingDiagnostic)
