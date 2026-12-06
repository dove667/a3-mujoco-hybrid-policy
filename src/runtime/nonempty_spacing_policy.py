"""Test bounded packet spacing after local occupancy and nonempty rim tracking."""
import numpy as np
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_packet_spacing import NonemptyPacketSpacing
from occupied_target_rim_policy import OccupiedTargetRimDiagnostic
from occupied_target_rim_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class NonemptySpacingDiagnostic(OccupiedTargetRimDiagnostic):
    def restore_nonempty_spacing(self):
        helper = getattr(self, "nonempty_spacing", None)
        if helper is not None:
            helper.restore()
            self.nonempty_spacing = None

    def reset(self, context):
        self.restore_nonempty_spacing()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.nonempty_spacing = None
        declaration = next(e for e in self.events
                           if e.get("event") == "declare_public_nonempty_target_plan")
        reason = "outside_nonempty_route"
        if declaration["enabled"] and self.variable_branch:
            scene = next(e["refined"] for e in self.events
                         if e.get("event") == "initial_public_target_scene")
            probabilities = np.asarray(scene["instances"][0]["occupied_slot_probabilities"][:10])
            occupied = (probabilities >= .95).reshape(-1, 2).T
            try:
                self.nonempty_spacing = NonemptyPacketSpacing(self.inner.controller, occupied, self.emit_neural)
                reason = "public_occupied_and_new_reservations_with_bounded_wall_margin"
            except ValueError as error:
                reason = str(error)
        self.emit_neural({
            "event": "declare_nonempty_packet_spacing", "enabled": self.nonempty_spacing is not None,
            "reason": reason, "input_contract": "Public initial occupancy,nominal CAD and own packet reservations",
            "scope": "Confident single nonempty cap10;at most4mm outward shift,at least2mm nominal wall margin",
            "unchanged": "All weights,source/grasp/contact,nonempty rim,orientation and release rules",
        })

    def close(self):
        self.restore_nonempty_spacing()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(NonemptySpacingDiagnostic)
