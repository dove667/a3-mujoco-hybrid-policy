"""Compare learned public payload feedback with the unrefined variable-packet parent."""

import os

from dual_target_continuation import install_base_geometry_hook
from high_preinsert_target_ablation import UnrefinedHighPreinsertDiagnostic
from multitarget_policy import configured
from reference_neural_held_pose import PublicGraspReference
from variable_neural_payload import NominalNeuralPayload


class VariablePayloadDiagnostic(UnrefinedHighPreinsertDiagnostic):
    def restore_variable_payload(self):
        auxiliary = getattr(self, "variable_payload", None)
        if auxiliary is not None:
            if auxiliary.vision.estimate != auxiliary.estimate:
                raise ValueError("Another component replaced the payload vision hook")
            auxiliary.restore()
            self.variable_payload = None
        self.variable_payload_reference = None

    def reset(self, context):
        self.restore_variable_payload()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.variable_payload = None
        self.variable_payload_reference = None
        if self.variable_branch:
            self.variable_payload_reference = PublicGraspReference()
            self.variable_payload = NominalNeuralPayload(
                self.inner, self.variable_payload_reference,
                os.environ["A3_REFERENCE_HELD_WEIGHTS"], self.emit_neural,
            )
        self.emit_neural({
            "event": "declare_public_variable_neural_payload",
            "enabled": self.variable_payload is not None,
            "scope": "Existing frozen RGB reference model,original public visibility/count/grip admission,current nominal CAD bounds",
            "unchanged": "No source/grasp/force threshold changes;no static target refinement or packet spacing",
        })

    def act(self, observation, task=""):
        reference = getattr(self, "variable_payload_reference", None)
        if reference is not None:
            reference.before_action(observation)
        action = super().act(observation, task)
        reference = getattr(self, "variable_payload_reference", None)
        if reference is not None:
            reference.after_action_selection(observation, self.inner.controller.stage)
        return action

    def close(self):
        self.restore_variable_payload()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(VariablePayloadDiagnostic)
