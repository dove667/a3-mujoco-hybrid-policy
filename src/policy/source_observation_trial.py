"""Retry a publicly visible source window after prolonged empty observations."""

import math

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller
from retry_source_windows import SourceRetryWindows
from source_observation_retry import SourceObservationRetry
from occupancy_model import confirmed_windows


class ObservationOnlySourceWindows(SourceRetryWindows):
    def __init__(self, control, probability, emit):
        super().__init__(control, probability, emit)
        self.failed_windows = set()

    def maybe_switch(self):
        # SourceObservationRetry owns the observation-time trigger for this helper.
        return


class MeasuredSourceRetry:
    """Handle observation retries after the native controller retreats empty."""

    def __init__(self, helper, emit):
        super().__init__(helper, emit)
        self.reported_no_alternative = set()
        self.empty_retreat = None

    def eligible_after_empty_retreat(self, control, window):
        last_transition = control.transition_history[-1] if control.transition_history else {}
        key = control.batch_index, window
        if control.stage not in ("SELECT", "SOURCE_OBSERVE"):
            self.empty_retreat = None
            return False
        if last_transition.get("from") == "RECOVER_CLEAR" and last_transition.get("to") == "SELECT":
            self.empty_retreat = key
        if (self.empty_retreat != key or control.ledger.get("state") != "recovery_needed"
                or not window or control.current_report is not None or control._obs is None
                or getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(name) for name in (
                    "held_indices", "taken_indices", "extracted_candidate_indices",
                ))):
            return False
        pads = control._obs["observation.force"][12:14]
        return len(pads) == 2 and all(math.isfinite(force) and force < .12 for force in pads)

    def maybe_switch_after_retreat(self):
        control = self.control
        ledger = control.ledger
        window = tuple(ledger["planned_indices"])
        if not self.eligible_after_empty_retreat(control, window):
            super().maybe_switch()
            return

        # The native empty retreat leaves the ledger in recovery_needed after SELECT.
        # Expose planned state only to the bounded observation helper.
        ledger["state"] = "planned"
        try:
            super().maybe_switch()
        finally:
            if tuple(ledger["planned_indices"]) == window:
                ledger["state"] = "recovery_needed"
        if tuple(ledger["planned_indices"]) != window:
            ledger["recovery_indices"] = []
            control._source_reassociation_pending = None
            self.empty_retreat = None
            self.emit({
                "event": "switch_source_after_empty_retreat", "batch": control.batch_index,
                "previous_indices": list(window), "next_indices": list(ledger["planned_indices"]),
                "motor": control.total_steps,
            })

    def maybe_switch(self):
        self.maybe_switch_after_retreat()
        control = self.control
        key = self.key
        if (key is None or key in self.reported_no_alternative or control.stage != "SELECT"
                or control.total_steps - self.start_step < self.minimum_observation_steps):
            return
        self.reported_no_alternative.add(key)
        groups = confirmed_windows(self.helper.probability, 5, .95)
        self.emit({
            "event": "source_observation_retry_without_window",
            "batch": key[0], "planned_indices": list(key[1]),
            "total_initial_rgb_windows": len(groups),
            "motor": control.total_steps,
        })


class MeasuredSourceObservationRetry(MeasuredSourceRetry, SourceObservationRetry):
    """Use the native retry ranking with shared empty-retreat handling."""


class SourceObservationTrial(PlacementLedgerContinuityDiagnostic):
    observation_retry = None
    observation_windows = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.observation_retry is not None:
            return
        control = policy_controller(self)
        probability = next((
            row["probability"] for row in self.events
            if row.get("event") == "initial_rgb_source_occupancy"
        ), None)
        if control is None or probability is None or len(control.slots) not in (10, 20):
            return
        transport = getattr(self, "transport_step_helper", None)
        if not self.variable_branch and (transport is None or transport.control is not control):
            return

        existing = getattr(self, "first_source_retry", None)
        if existing is None or existing.control is not control or not hasattr(existing, "failed_windows"):
            existing = ObservationOnlySourceWindows(control, probability, self.emit_neural)
            self.observation_windows = existing
        self.observation_retry = self.make_observation_retry(existing)
        self.emit_neural({
            "event": "enable_source_observation_retry",
            "minimum_steps": self.observation_retry.minimum_observation_steps,
            "maximum_switches": self.observation_retry.maximum_extra_switches_per_batch,
        })

    def make_observation_retry(self, helper):
        return MeasuredSourceObservationRetry(helper, self.emit_observation_retry)

    def emit_observation_retry(self, event):
        self.emit_neural(event)

    def restore_observation_retry(self):
        if self.observation_retry is not None:
            self.observation_retry.restore()
            self.observation_retry = None
        if self.observation_windows is not None:
            self.observation_windows.restore()
            self.observation_windows = None

    def reset(self, context):
        self.restore_observation_retry()
        super().reset(context)

    def close(self):
        self.restore_observation_retry()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceObservationTrial)
