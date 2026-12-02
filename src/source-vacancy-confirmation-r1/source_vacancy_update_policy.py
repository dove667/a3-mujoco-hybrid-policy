"""Apply a verified vacancy proposal using the existing source request wrapper."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from retry_source_windows import SourceRetryWindows
from source_vacancy_readout_policy_r2 import SourceVacancyReadoutDiagnosticR2
from source_vacancy_reservation_update import validated_update


class VacancySourceRequests(SourceRetryWindows):
    def maybe_switch(self):
        """Source reservations were already selected from verified views."""


class SourceVacancyUpdateDiagnostic(SourceVacancyReadoutDiagnosticR2):
    vacancy_requests = None

    def reset(self, context):
        self.restore_vacancy_requests()
        super().reset(context)

    def act(self, observation, task=""):
        self.vacancy_current_pads = observation["observation.force"][12:14]
        return super().act(observation, task)

    def finalize_vacancy_readout(self, control):
        super().finalize_vacancy_readout(control)
        event = self.events[-1]
        groups = validated_update(control, event, self.vacancy_current_pads)
        if groups is None:
            return
        baseline = next(row["presence"] for row in self.events
                        if row.get("event") == "initial_public_neural_source_geometry")
        requests = VacancySourceRequests(control, baseline, self.emit_neural)
        requests.selected = groups
        for batch, group in groups.items():
            control.batch_ledger[batch]["planned_indices"] = list(group["indices"])
            control._source_memory.pop(batch, None)
        control._alignment_geometry = None
        self.vacancy_requests = requests
        self.emit_neural({
            "event": "replan_after_verified_public_source_vacancy",
            "source_column": event["source_column"],
            "source_observation_motors": event["proposed_local_shift"]["motors"],
            "previous_reservations": event["current_public_reservations"],
            "changed_groups": groups,
        })

    def restore_vacancy_requests(self):
        if self.vacancy_requests is not None:
            self.vacancy_requests.restore()
            self.vacancy_requests = None

    def close(self):
        self.restore_vacancy_requests()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceVacancyUpdateDiagnostic)
