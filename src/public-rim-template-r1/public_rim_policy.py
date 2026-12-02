"""Refresh complete-packet large-target geometry with a public rigid-rim tracker."""

from dual_target_continuation import install_base_geometry_hook
from large_sparse_complete_policy import LargeSparseCompleteDiagnostic
from large_sparse_complete_policy import make_candidate as make_control
from multitarget_policy import configured
from public_rim_template import PublicRimTemplate
from rim_transport_refresh import RimTransportRefresh

__all__ = ["make_candidate", "make_control"]


class PublicRimDiagnostic(LargeSparseCompleteDiagnostic):
    def restore_rim_refresh(self):
        refresh = getattr(self, "rim_refresh", None)
        if refresh is not None:
            refresh.restore()
            self.rim_refresh = None

    def reset(self, context):
        self.restore_rim_refresh()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.rim_refresh = None
        route = next(event for event in self.events
                     if event.get("event") == "declare_large_sparse_complete_source_route")
        reason = "outside_complete_large_route"
        if route["enabled"]:
            initial = next(event["refined"] for event in self.events
                           if event.get("event") == "initial_public_target_scene")
            try:
                tracker = PublicRimTemplate(initial)
            except ValueError:
                reason = "initial_public_rim_unresolved"
            else:
                self.rim_refresh = RimTransportRefresh(
                    self.inner.vision, self.inner.controller, tracker, self.emit_neural)
                reason = "initial_public_rim_supported"
        self.emit_neural({
            "event": "declare_current_public_rim", "enabled": self.rim_refresh is not None,
            "reason": reason,
            "scope": "Existing single empty complete-packet cap20 branch only",
            "input_contract": "Initial inferred capacity and current RGB rim;public camera calibration",
            "timing": "TRANSPORT/PREPLACE_OBSERVE;helper cache30own steps,reset each batch",
            "unchanged": "Weights,source/grasp/force/slip rules and frozen PLACE goal",
        })

    def close(self):
        self.restore_rim_refresh()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(PublicRimDiagnostic)
