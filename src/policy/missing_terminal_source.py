"""Replace a missing final packet using the retained public source lattice."""

import numpy as np
import source_xy_policy as source_xy

from deferred_source_trial import ALIGNMENT_FAILURES, reset_source_observation
from retained_front_grid import FrontGridScope
from source_xy_prior import SourceXYPrior
from terminal_gap_window import choose_complete_terminal_window
from variable_neural_geometry import packet_indices


class MissingTerminalSource:
    """Choose an untouched column while retaining native source and grasp checks."""

    terminal_source_lattice = None

    def reset(self, context):
        self.terminal_source_lattice = None
        self.missing_terminal_evidence = None
        self.missing_terminal_sample = -10
        self.missing_terminal_replaced = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is not None and self.final_initial_upright is not None:
            self.terminal_source_lattice = geometry.endpoints.copy()

    def maybe_refresh_source(self, observation):
        super().maybe_refresh_source(observation)
        geometry = self.variable_geometry_helper
        if (
            self.terminal_source_lattice is None or self.missing_terminal_replaced
            or geometry.last_refresh_rejection not in (
                "planned_presence_or_posture_uncertain", "completed_source_still_predicted_present",
            )
        ):
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        if (
            control.batch_index != 3 or control.stage not in ("SELECT", "SOURCE_OBSERVE")
            or geometry.active is not None or getattr(control, "_carrying_recovery", False)
            or observation.get("safety_stop")
            or control.current_report is not None
            or any(control.ledger.get(field) for field in ("held_indices", "taken_indices", "extracted_candidate_indices"))
        ):
            return

        current = packet_indices(control)
        source = adapter.operation()["source"]
        if not current or current != tuple(source["indices"]):
            return
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12 or wrist[2] < rim + .018:
            return

        # The earlier new-batch view sees the old window clear of the wrist.
        # During a retry the wrist can remain over that window at its safe hover.
        high_rejection = next((
            row for row in reversed(self.events)
            if row.get("event") == "reject_public_variable_source_refresh"
            and row.get("batch") == control.batch_index
            and 0 <= control.total_steps - row.get("motor_index", -1000) <= 500
        ), None)
        if high_rejection is None or sum(high_rejection["presence"][i] <= .05 for i in current) < 3:
            return

        missing_attempt = any(
            report.get("batch_index") == 3 and tuple(report.get("indices") or ()) == current
            and report.get("reason") in ALIGNMENT_FAILURES and not report.get("grasp_verified")
            for report in control.batch_reports
        )
        releases = [
            report for report in control.batch_reports
            if report.get("grasp_verified") is True and report.get("count_verified") is True
            and report.get("release_state") == "valid" and report.get("observed_held_count") == 5
        ]
        if not missing_attempt or {report["batch_index"] for report in releases} != {0, 1, 2}:
            return

        step = control.total_steps
        if step - self.missing_terminal_sample < 6:
            return
        self.missing_terminal_sample = step
        grid = FrontGridScope(self.occupancy_reader, self.terminal_source_lattice)
        try:
            presence = np.asarray(self.occupancy_reader.read(observation), dtype=float)
        finally:
            grid.restore()
        if np.count_nonzero(presence[list(current)] <= .05) < 3:
            self.missing_terminal_evidence = None
            return

        standing = np.minimum(self.final_initial_upright, self.tail_reader.read(observation))
        blocked = {source["column"], *geometry.blocked_columns}
        blocked.update(slot // 20 + 1 for report in releases for slot in report["indices"])
        choice = choose_complete_terminal_window(self.tail_initial_presence, presence, standing, blocked)
        if choice is None:
            self.missing_terminal_evidence = None
            return
        replacement, _, _ = choice
        slots = replacement["indices"]
        previous = self.missing_terminal_evidence
        if previous is None or previous[:2] != (current, slots) or step - previous[2] > 50:
            self.missing_terminal_evidence = current, slots, step
            return
        if control.stage != "SELECT" or control._source_view_active_packet is not None:
            return

        adapter.operation()["source"] = replacement
        control.ledger.update(state="planned", planned_indices=slots.copy(), recovery_indices=[])
        control.source_column = replacement["column"]
        control._source_memory.pop(control.batch_index, None)
        reset_source_observation(control)
        source_xy.ACTIVE_PRIOR = SourceXYPrior(self.terminal_source_lattice, presence)
        self.missing_terminal_replaced = True
        self.install_tail_view(geometry)
        self.emit_neural({
            "event": "replace_missing_terminal_source_with_observed_untouched_column",
            "batch": control.batch_index, "previous_indices": list(current),
            "selected_group": replacement, "evidence_steps": [previous[2], step],
            "minimum_fresh_presence": float(min(presence[slots])),
            "minimum_corroborated_upright": float(min(standing[slots])),
        })
