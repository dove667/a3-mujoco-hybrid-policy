"""Test occupancy-aware initial transfers with existing public perception and control."""
import os

import multitarget_policy as parent
from occupied_controller_plan import apply_half_filled_plan
from occupied_target_plan import select_half_filled_plan
from prefill_context_runtime import PrefillContextReader
from public_controller_readout import policy_controller


class OccupiedTargetDiagnostic(parent.EnabledMultiTargetDiagnostic):
    enable_occupied_plan = False

    def reset(self, context):
        self.occupied_target_plan = None
        self.occupied_plan_attempted = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        prediction = next(event["coarse"] for event in self.events
                          if event.get("event") == "initial_public_target_scene")
        capacity = self.events[0]["capacity"]
        slot_plan = select_half_filled_plan(prediction, capacity)
        context = None
        if slot_plan is not None:
            reader = PrefillContextReader(os.environ["A3_PREFILL_CONTEXT_WEIGHTS"])
            context = reader.read(observation, capacity)
            if context["occupied_column"] == slot_plan["occupied_column"] + 1:
                self.occupied_target_plan = slot_plan
        self.events.append({
            "event": "initial_public_occupied_target_plan",
            "slot_plan": slot_plan, "context_prediction": context,
            "accepted_plan": self.occupied_target_plan,
            "enabled": self.enable_occupied_plan,
            "input_contract": "Initial public RGB predictions and public inferred capacity only",
            "scope": "Exactly one five-slot column full and the other empty; fixed two-model agreement",
        })

    def ensure_anchor(self):
        super().ensure_anchor()
        if (not self.enable_occupied_plan or self.occupied_target_plan is None
                or self.occupied_plan_attempted):
            return
        control = policy_controller(self)
        if control is None:
            return
        self.occupied_plan_attempted = True
        before = {
            "batch_sizes": list(control.batch_sizes), "batch_index": control.batch_index,
            "source_indices": [list(entry["planned_indices"]) for entry in control.batch_ledger],
        }
        installed = apply_half_filled_plan(control, self.occupied_target_plan)
        self.events.append({
            "event": "install_public_occupied_target_plan", "motor_frame": self.steps,
            "installed": installed, "controller_steps": control.total_steps,
            "plan": self.occupied_target_plan, "before": before,
            "after": {
                "batch_sizes": list(control.batch_sizes), "batch_index": control.batch_index,
                "source_indices": [list(entry["planned_indices"]) for entry in control.batch_ledger],
            },
            "input_contract": "Public initial occupancy consensus and own unstarted batch ledger; no evaluator labels",
        })


class EnabledOccupiedTargetDiagnostic(OccupiedTargetDiagnostic):
    enable_occupied_plan = True


def make_control():
    return parent.configured(OccupiedTargetDiagnostic)


def make_candidate():
    return parent.configured(EnabledOccupiedTargetDiagnostic)
