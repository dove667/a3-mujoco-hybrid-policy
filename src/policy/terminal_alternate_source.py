"""Reobserve an unused source column after repeated empty final alignment attempts."""

import numpy as np

from deferred_source_trial import ALIGNMENT_FAILURES, reset_source_observation
from dual_target_continuation import install_base_geometry_hook
from integrated_box_recovery import IntegratedBoxRecovery
from multitarget_policy import configured
from variable_neural_geometry import packet_indices


REQUIRED_ALIGNMENT_FAILURES = 3
MINIMUM_INITIAL_PRESENCE = .95
MINIMUM_FRESH_PRESENCE = .90
MINIMUM_FRESH_UPRIGHT = .98


def choose_unused_column(initial, presence, upright, blocked):
    candidates = []
    for column in range(1, 5):
        if column in blocked:
            continue
        slots = list(range((column - 1) * 20, (column - 1) * 20 + 5))
        present, standing = float(min(presence[slots])), float(min(upright[slots]))
        if (min(initial[slots]) >= MINIMUM_INITIAL_PRESENCE and present >= MINIMUM_FRESH_PRESENCE
                and standing >= MINIMUM_FRESH_UPRIGHT):
            candidates.append((min(present, standing), column, slots, present, standing))
    if not candidates:
        return None
    confidence, column, slots, present, standing = max(candidates, key=lambda row: (row[0], -row[1]))
    selected = dict(column=column, start=0, indices=slots, count=5, confidence=confidence)
    return selected, present, standing


class TerminalAlternateSource(IntegratedBoxRecovery):
    terminal_source_failures = frozenset(ALIGNMENT_FAILURES)
    review_failed_observation_window = False
    last_terminal_source_review = None
    used_terminal_alternate = False

    def start(self, observation):
        self.last_terminal_source_review = None
        self.used_terminal_alternate = False
        super().start(observation)

    def maybe_refresh_source(self, observation):
        self.review_terminal_source_alignment(observation)
        super().maybe_refresh_source(observation)

    def choose_terminal_source(self, initial, presence, upright, blocked, observation):
        return choose_unused_column(initial, presence, upright, blocked)

    def review_terminal_source_alignment(self, observation):
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is None or geometry.active is not None or self.used_terminal_alternate:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        if (len(control.slots) != 20 or control.batch_sizes != [5, 5, 5, 5]
                or adapter.initial_count or control.batch_index != 3 or control.stage != "SELECT"
                or control.remaining_steps < 420 or getattr(control, "_carrying_recovery", False)
                or getattr(control, "_source_view_active_packet", None) is not None
                or any(control.ledger.get(field) for field in (
                    "held_indices", "taken_indices", "extracted_candidate_indices"))):
            return

        completed = set(control.completed_indices)
        retry = self.observation_retry
        retry_selection = (
            retry.helper.selected.get(control.batch_index)
            if retry is not None and retry.control is control else None
        )
        reports = control.batch_reports
        releases = {report["batch_index"] for report in reports
                    if report.get("grasp_verified") is True and report.get("count_verified") is True
                    and report.get("release_state") == "valid"}
        current = packet_indices(control)
        source = adapter.operation()["source"]
        registered_source = retry_selection or source
        if (len(completed) != 15 or releases != {0, 1, 2}
                or current != tuple(registered_source["indices"])
                or (retry_selection is not None and not self.review_failed_observation_window)):
            return
        terminal_reports = [report for report in reports if report.get("batch_index") == 3]
        recent = terminal_reports[-REQUIRED_ALIGNMENT_FAILURES:]
        if (len(recent) != REQUIRED_ALIGNMENT_FAILURES
                or len({report.get("attempt") for report in recent}) != REQUIRED_ALIGNMENT_FAILURES
                or any(report.get("grasp_verified") or report.get("count_verified") for report in terminal_reports)
                or any(tuple(report.get("indices", ())) != current
                       or report.get("reason") not in self.terminal_source_failures for report in recent)):
            return
        attempt = recent[-1]["attempt"]
        if self.last_terminal_source_review == attempt:
            return

        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        clearance = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        if (pads.shape != (2,) or not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12
                or wrist[2] < clearance or observation.get("safety_stop")):
            return

        self.last_terminal_source_review = attempt
        presence = np.asarray(self.occupancy_reader.read(observation))
        upright = np.asarray(self.conditional_reader.read(observation))
        if (not np.allclose(geometry.endpoints, self.occupancy_reader.last_endpoints, atol=1e-6, rtol=0.)
                or not np.allclose(geometry.endpoints, self.conditional_reader.last_endpoints, atol=1e-6, rtol=0.)):
            return
        blocked = {source["column"], registered_source["column"],
                   *(slot // 20 + 1 for slot in completed), *geometry.blocked_columns}
        choice = self.choose_terminal_source(geometry.presence, presence, upright, blocked, observation)
        if choice is None:
            return
        selected, present, standing = choice
        adapter.operation()["source"] = selected
        if retry_selection is not None:
            retry.helper.failed_windows.add(current)
            retry.helper.selected[control.batch_index] = selected
            retry.reset_age()
        control.source_column = selected["column"]
        control.ledger.update(state="planned", planned_indices=list(selected["indices"]), recovery_indices=[])
        control._source_memory.pop(3, None)
        reset_source_observation(control)
        self.used_terminal_alternate = True
        self.emit_neural({
            "event": "switch_final_packet_to_unused_source_column", "batch": 3,
            "previous_slots": list(current), "selection": selected,
            "minimum_presence": present, "minimum_upright": standing,
            "failed_attempts": [report["attempt"] for report in recent],
            "failed_reasons": [report["reason"] for report in recent],
            "replaces_failed_observation_window": retry_selection is not None,
        })
        self.install_tail_view(geometry)


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalAlternateSource)
