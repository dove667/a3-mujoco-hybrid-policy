"""Retain static target refinement while testing the variable payload model."""

import os

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_policy import HighPreinsertDiagnostic
from multitarget_policy import configured
from reference_neural_held_pose import PublicGraspReference
from variable_neural_payload import NominalNeuralPayload
from variable_payload_policy import VariablePayloadDiagnostic


class RefinedPayloadDiagnostic(VariablePayloadDiagnostic):
    def start(self, observation):
        # Initialize the refined parent directly; reuse payload act/reset/close.
        HighPreinsertDiagnostic.start(self, observation)
        self.variable_payload = None
        self.variable_payload_reference = None
        if self.variable_branch:
            self.variable_payload_reference = PublicGraspReference()
            self.variable_payload = NominalNeuralPayload(
                self.inner, self.variable_payload_reference,
                os.environ["A3_REFERENCE_HELD_WEIGHTS"], self.emit_neural,
            )
        self.emit_neural({
            "event": "declare_refined_variable_neural_payload",
            "enabled": self.variable_payload is not None,
            "static_target_refinement": True,
            "scope": "Same frozen model and public admission,retain parent target correction",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(RefinedPayloadDiagnostic)
