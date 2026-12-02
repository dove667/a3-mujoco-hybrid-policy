"""Test singleton angle fusion against the frozen full-neural payload parent."""

import variable_payload_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from singleton_rotation_feedback import SingletonRotationPayload
from variable_payload_policy import VariablePayloadDiagnostic


class SingletonRotationDiagnostic(VariablePayloadDiagnostic):
    def start(self, observation):
        original = variable_payload_policy.NominalNeuralPayload
        variable_payload_policy.NominalNeuralPayload = SingletonRotationPayload
        try:
            super().start(observation)
        finally:
            if variable_payload_policy.NominalNeuralPayload is not SingletonRotationPayload:
                raise ValueError("Payload factory changed during isolated startup")
            variable_payload_policy.NominalNeuralPayload = original
        self.emit_neural({
            "event": "declare_public_singleton_rotation_fusion",
            "enabled": self.variable_branch,
            "scope": "Observed singleton rotation only;neural centers and2..5packet poses retained",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SingletonRotationDiagnostic)
