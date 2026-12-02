"""Test first-source retention with the same public occupancy model and target plan."""

import occupied_target_policy as parent
from occupied_first_source import use_first_source_window
from multitarget_policy import configured
from public_controller_readout import policy_controller


class FirstSourceDiagnostic(parent.EnabledOccupiedTargetDiagnostic):
    enable_first_source = False

    def reset(self, context):
        self.first_source_attempted = False
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.enable_first_source
            or self.first_source_attempted
            or self.occupied_target_plan is None
        ):
            return
        control = policy_controller(self)
        active = getattr(self.inner, "active", None)
        if control is None or active is None or not self.occupied_plan_attempted:
            return
        self.first_source_attempted = True
        before = [list(e["planned_indices"]) for e in control.batch_ledger]
        changed = use_first_source_window(control, active)
        self.events.append(
            {
                "event": "assign_first_public_source_to_remaining_target",
                "motor_frame": self.steps,
                "changed": changed,
                "source_indices_before": before,
                "source_indices_after": [
                    list(e["planned_indices"]) for e in control.batch_ledger
                ],
                "target_batch_sizes": list(control.batch_sizes),
                "target_batch_index": control.batch_index,
                "selected_source": active.plan[control.batch_index]
                if control.batch_index < len(active.plan)
                else None,
                "input_contract": "Accepted public occupancy plan and existing reach-ordered public source windows; no evaluator labels",
            }
        )


class EnabledFirstSourceDiagnostic(FirstSourceDiagnostic):
    enable_first_source = True


def make_control():
    return configured(FirstSourceDiagnostic)


def make_candidate():
    return configured(EnabledFirstSourceDiagnostic)
