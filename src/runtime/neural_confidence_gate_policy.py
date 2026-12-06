"""Ablate strict, posture-only and joint gates using identical source models."""

import neural_source_geometry_policy_r2 as parent
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from neural_confidence_gates import set_confidence_gate


class GateDiagnostic(parent.EnabledNeuralGeometryDiagnostic):
    presence_limit = 0.95
    upright_limit = 0.98

    def reset(self, context):
        super().reset(context)
        self.neural_gate_configured = False

    def ensure_anchor(self):
        super().ensure_anchor()
        helper = getattr(self, "neural_source_geometry", None)
        if helper is None or self.neural_gate_configured:
            return
        set_confidence_gate(
            helper, self.presence_limit, self.upright_limit, self.emit_neural
        )
        self.neural_gate_configured = True


class Posture85Diagnostic(GateDiagnostic):
    upright_limit = 0.85


class Joint90_85Diagnostic(Posture85Diagnostic):
    presence_limit = 0.90


def make_strict():
    install_base_geometry_hook()
    return configured(GateDiagnostic)


def make_posture85():
    install_base_geometry_hook()
    return configured(Posture85Diagnostic)


def make_joint90_85():
    install_base_geometry_hook()
    return configured(Joint90_85Diagnostic)
