"""Compare reference availability alone with a separately declared texture threshold."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from payload_reference_scope_r2 import PayloadReferenceScope
from static_refined_policy import StaticRefinedDiagnostic


class CaptureOnlyDiagnostic(StaticRefinedDiagnostic):
    minimum_correlation = 0.9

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
                self.inner.controller, self.emit_neural,
                minimum_correlation=self.minimum_correlation,
                preserve=self.preserve_refresh_rgb,
            )
        self.emit_neural({
            "event": "declare_public_payload_reference_r2",
            "enabled": self.variable_branch,
            "minimum_correlation": self.minimum_correlation,
            "reference": "Fresh high-confidence lift/initial carry fit, at most3 calls and5mm from public source-high position",
            "input_contract": "Public RGB/EEF/contact/clamp, public fitted count/width/pose and own history",
        })

    def close(self):
        self.restore_payload_reference()
        super().close()


class CaptureTextureDiagnostic(CaptureOnlyDiagnostic):
    minimum_correlation = 0.85


def make_capture_only():
    install_base_geometry_hook()
    return configured(CaptureOnlyDiagnostic)


def make_capture_and_texture():
    install_base_geometry_hook()
    return configured(CaptureTextureDiagnostic)
