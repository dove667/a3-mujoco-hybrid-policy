"""Test source-observation recovery inside the frozen nominal-geometry system."""

import public_dual_geometry_policy as parent
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured

from source_observation_retry import SourceObservationRetry


class SourceObservationDiagnostic(parent.EnabledNominalDualDiagnostic):
    enable_observation_retry = False

    def reset(self, context):
        helper = getattr(self, "source_observation_retry", None)
        if helper is not None:
            helper.restore()
        self.source_observation_retry = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        existing = getattr(self, "first_source_retry", None)
        if (
            self.enable_observation_retry
            and existing is not None
            and self.source_observation_retry is None
        ):
            self.source_observation_retry = SourceObservationRetry(
                existing, self.emit_observation_retry
            )

    def emit_observation_retry(self, event):
        self.events.append(
            {
                **event,
                "motor_index": len(self.executed_actions),
                "timing_basis": "Zero-based index of the next final returned motor command",
            }
        )

    def close(self):
        helper = getattr(self, "source_observation_retry", None)
        if helper is not None:
            helper.restore()
            self.source_observation_retry = None
        super().close()


class EnabledSourceObservationDiagnostic(SourceObservationDiagnostic):
    enable_observation_retry = True


def make_control():
    install_base_geometry_hook()
    return configured(SourceObservationDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledSourceObservationDiagnostic)
