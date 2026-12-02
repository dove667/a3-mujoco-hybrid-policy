"""Attach the continuation experiment to the frozen variable-packet policy."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control

from continuation_gap_probe import ContinuationGapProbe


class ContinuationGapDiagnostic(Stable90Diagnostic):
    continuation_probe = None

    def start(self, observation):
        super().start(observation)
        if self.variable_branch and len(self.inner.controller.slots) == 20:
            self.continuation_probe = ContinuationGapProbe(self.inner.controller, self.emit_neural)

    def restore_continuation_probe(self):
        if self.continuation_probe is not None:
            self.continuation_probe.restore()
            self.continuation_probe = None

    def reset(self, context):
        self.restore_continuation_probe()
        super().reset(context)

    def close(self):
        self.restore_continuation_probe()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(ContinuationGapDiagnostic)
