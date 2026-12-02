"""Corroborate transport-time pose jumps inside the public visual hybrid actor."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from payload_reference_scope import PayloadReferenceScope
from static_refined_policy import StaticRefinedDiagnostic


class PayloadReferenceDiagnostic(StaticRefinedDiagnostic):
    def restore_payload_reference(self):
        scope = getattr(self, "payload_reference_scope", None)
        if scope is not None:
            scope.restore()
            self.payload_reference_scope = None

    def reset(self, context):
        self.restore_payload_reference()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch:
            self.payload_reference_scope = PayloadReferenceScope(
                self.inner.controller, self.emit_neural
            )
        self.emit_neural({
            "event": "declare_public_payload_reference",
            "enabled": self.variable_branch,
            "input_contract": "Public wrist RGB, public pad force, clamp command, fitted width/count and own lift-time pose; no task ID, seed or physical labels",
            "scope": "TRANSPORT only; two consecutive foreground correlations>=.90 with stable contact/count/width before filtering fitted slip>4mm",
        })

    def close(self):
        self.restore_payload_reference()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(PayloadReferenceDiagnostic)
