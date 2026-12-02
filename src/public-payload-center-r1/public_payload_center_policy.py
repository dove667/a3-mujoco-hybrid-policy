"""Test geometric-center/learned-posture composition on the frozen sparse-source parent."""

import variable_payload_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from payload_center_arbitration import PlacementCenterScope, PublicCenterPayload
from sparse_complete_policy import SparseCompleteDiagnostic
from sparse_complete_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class PublicPayloadCenterDiagnostic(SparseCompleteDiagnostic):
    def restore_placement_center(self):
        scope = getattr(self, "placement_center_scope", None)
        if scope is not None:
            scope.restore()
            self.placement_center_scope = None

    def reset(self, context):
        self.restore_placement_center()
        super().reset(context)

    def start(self, observation):
        original = variable_payload_policy.NominalNeuralPayload
        variable_payload_policy.NominalNeuralPayload = PublicCenterPayload
        try:
            super().start(observation)
        finally:
            if variable_payload_policy.NominalNeuralPayload is not PublicCenterPayload:
                raise ValueError("Payload constructor changed during isolated startup")
            variable_payload_policy.NominalNeuralPayload = original
        if self.variable_branch:
            self.placement_center_scope = PlacementCenterScope(
                self.inner.controller, self.emit_neural)
        self.emit_neural({
            "event": "declare_public_payload_center_arbitration",
            "enabled": self.variable_branch,
            "unchanged": "All weights,NN posture/slip,source controls,target tracking andtask routing",
            "gate": "Empty two-column/five-row target,count5,rawpose>=.85,count>=.65,age<=4,centeragreement<=6mm",
        })

    def close(self):
        self.restore_placement_center()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(PublicPayloadCenterDiagnostic)
