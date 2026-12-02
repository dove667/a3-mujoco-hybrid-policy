"""Test gated broad-center correction with all frozen model weights unchanged."""
import variable_payload_policy as variable
from bounded_neural_payload import BoundedNeuralPayload
from dual_target_continuation import install_base_geometry_hook
from fragment_rim_policy import FragmentRimDiagnostic
from fragment_rim_policy import make_candidate as make_control
from multitarget_policy import configured

__all__ = ["make_candidate", "make_control"]


class BoundedPayloadDiagnostic(FragmentRimDiagnostic):
    def start(self, observation):
        previous = variable.NominalNeuralPayload
        variable.NominalNeuralPayload = BoundedNeuralPayload
        try:
            super().start(observation)
        finally:
            variable.NominalNeuralPayload = previous
        self.emit_neural({
            "event": "declare_bounded_payload_center",
            "enabled": self.variable_branch and len(self.inner.controller.slots) == 20,
            "helper_installed": self.variable_branch,
            "scope": "Existing variable branch;only inferred cap20 and packet count5 may arm",
            "unchanged": "All16 weights,source/grasp/contact,target rim,spacing,orientation and release",
            "input_contract": "Public raw/learned held poses and confidence,own grasp generation and phase",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(BoundedPayloadDiagnostic)
