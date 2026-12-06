"""Test remaining-column transfers using public targets, source RGB and own progress."""

import multitarget_policy as parent
from dual_target_continuation import (
    extend_source_groups,
    install_base_geometry_hook,
    install_continuation,
)
from public_controller_readout import policy_controller


class ContinuationDiagnostic(parent.EnabledMultiTargetDiagnostic):
    enable_continuation = False
    owned_action_horizon = 6000

    def reset(self, context):
        self.continuation_attempted = False
        self.continuation_installed = False
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        control = policy_controller(self)
        if (
            not self.enable_continuation
            or self.multitarget_schedule is None
            or control is None
        ):
            return
        if not self.continuation_attempted:
            self.continuation_attempted = True
            active = getattr(self.inner, "active", None)
            original = getattr(active, "plan", None)
            probability = next(
                e["probability"]
                for e in self.events
                if e.get("event") == "initial_rgb_source_occupancy"
            )
            groups = (
                extend_source_groups(original, probability)
                if original is not None
                else None
            )
            installed = groups is not None and install_continuation(control, groups)
            if installed:
                active.plan = groups
                self.multitarget_schedule = {
                    **self.multitarget_schedule,
                    "planned_counts": [5] * 4,
                    "batch_target_indices": [0, 1, 0, 1],
                }
                self.continuation_installed = True
            self.events.append(
                {
                    "event": "install_public_dual_target_continuation",
                    "motor_frame": self.steps,
                    "installed": installed,
                    "groups": groups,
                    "target_columns": [0, 1, 1, 0],
                    "input_contract": "Public initial empty target hypotheses, nominal two-column CAD, public source occupancy and own ledger; no evaluator quota",
                }
            )
        if self.continuation_installed:
            control.set_budget(
                self.owned_action_horizon - self.steps + control.total_steps
            )


class EnabledContinuationDiagnostic(ContinuationDiagnostic):
    enable_continuation = True


def make_control():
    install_base_geometry_hook()
    return parent.configured(ContinuationDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return parent.configured(EnabledContinuationDiagnostic)
