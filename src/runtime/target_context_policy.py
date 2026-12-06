"""Isolate target-fitter invalidation from the original continuation candidate."""

import continuation_policy as parent
from target_context_switch import switch_target_context
from multitarget_policy import configured


class TargetContextDiagnostic(parent.EnabledContinuationDiagnostic):
    enable_target_context_reset = False

    def reset(self, context):
        self.metric_target_instance = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        current = self.routed_target
        previous = self.metric_target_instance
        if current == previous:
            return
        active = getattr(self.inner, "active", None)
        transfer = getattr(active, "transfer", None)
        cleared = False
        if self.enable_target_context_reset:
            cleared = switch_target_context(
                transfer, previous=previous, current=current
            )
        self.metric_target_instance = current
        self.events.append(
            {
                "event": "switch_public_target_metric_context",
                "motor_frame": self.steps,
                "previous_target": previous,
                "current_target": current,
                "enabled": self.enable_target_context_reset,
                "cleared_inner_metric_fitter": cleared,
                "input_contract": "Own public-instance routing state; only target-specific visual cache is invalidated",
            }
        )


class EnabledTargetContextDiagnostic(TargetContextDiagnostic):
    enable_target_context_reset = True


def make_control():
    parent.install_base_geometry_hook()
    return configured(TargetContextDiagnostic)


def make_candidate():
    parent.install_base_geometry_hook()
    return configured(EnabledTargetContextDiagnostic)
