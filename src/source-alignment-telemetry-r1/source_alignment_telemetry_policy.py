"""Expose alignment observations from the frozen stable90 development policy."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from stable90_policy import Stable90Diagnostic

from source_alignment_telemetry import install_source_alignment_telemetry


class SourceAlignmentTelemetryDiagnostic(Stable90Diagnostic):
    restore_source_alignment = None

    def remove_source_alignment(self):
        restore = self.restore_source_alignment
        if restore is not None:
            restore()
            self.restore_source_alignment = None

    def reset(self, context):
        self.remove_source_alignment()
        super().reset(context)

    def close(self):
        self.remove_source_alignment()
        super().close()

    def start(self, observation):
        super().start(observation)
        control = self.inner.controller if self.variable_branch else policy_controller(self)
        self.restore_source_alignment = install_source_alignment_telemetry(control, self.emit_neural)
        self.emit_neural({
            "event": "declare_public_source_alignment_telemetry",
            "installed": self.restore_source_alignment is not None,
            "controller": type(control).__module__,
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceAlignmentTelemetryDiagnostic)
