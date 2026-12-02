"""Combine the new RGB capacity head with the previously tested final-source change."""

import json
import course_runtime
from alternate_last_source import choose_alternative, install_alternative
from public_controller_readout import policy_controller

class AlternateFinalSourceMixin:
    def start(self, observation):
        super().start(observation)
        initial = self.events[0]
        if initial["capacity"] != 20:
            return
        group = choose_alternative(initial["selected_column"], initial["source_readings"])
        control = policy_controller(self)
        installed = group is not None and install_alternative(control, group)
        event = {
            "event": "plan_final_packet_from_alternative_source",
            "installed": bool(installed),
            "original_column": initial["selected_column"],
            "alternative": None
            if group is None
            else {key: group[key] for key in ("column", "start", "indices", "confidence")},
        }
        self.events.append(event)
        print(json.dumps(event), flush=True)

class AlternateDiagnostic(AlternateFinalSourceMixin, course_runtime.DiagnosticBaseline):
    pass


def make_candidate():
    course_runtime.DiagnosticBaseline = AlternateDiagnostic
    return course_runtime.make_baseline()
