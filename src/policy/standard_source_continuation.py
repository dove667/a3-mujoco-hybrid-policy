"""Recover a standard five-cookie batch after repeated empty source observations."""

import numpy as np
from a3_dual_arm_sim.workflows.course_protocol import course_max_steps

from deferred_source_trial import ALIGNMENT_FAILURES, reset_source_observation
from occupancy_model import confirmed_windows
from public_controller_readout import policy_controller
from repeated_source_alignment_recovery import recoverable_insertion_failures


RECOVERY_CONTROL_STEPS = 500
MINIMUM_RECOVERY_STEPS = 300


class StandardSourceContinuation:
    """Use fresh public evidence before selecting a different source window."""

    def start(self, observation):
        self.standard_source_reviews = set()
        self.rejected_standard_windows = set()
        self.standard_source_windows = {}
        self.recovered_standard_source_batches = set()
        super().start(observation)

    def act(self, observation, task=""):
        retry = self.observation_retry
        control = policy_controller(self) if retry is not None else None
        if (
            control is not None and retry.control is control and not self.variable_branch
            and getattr(control, "explicit_packet_adapter", None) is None
            and list(control.batch_sizes) in ([5, 5], [5, 5, 5, 5])
            and control.batch_index > 0 and control.count == 5
            and control.current_report is None
            and control.ledger.get("state") in ("planned", "recovery_needed")
            and not getattr(control, "_carrying_recovery", False)
            and not any(control.ledger.get(key) for key in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
            and self.alignment_endpoints is not None
        ):
            if control.stage == "SELECT":
                self.review_standard_source(retry.helper, observation)
            elif control.stage == "RECOVER_PATH":
                self.review_stalled_empty_retreat(retry.helper, observation)
        return super().act(observation, task)

    def review_standard_source(self, helper, observation):
        control = helper.control
        batch = control.batch_index
        protocol_budget = course_max_steps("2x5" if len(control.batch_sizes) == 2 else "2x10")
        if protocol_budget - control.total_steps < MINIMUM_RECOVERY_STEPS:
            return
        current = tuple(control.ledger["planned_indices"])
        key = batch, current
        if len(current) != 5 or key in self.standard_source_reviews:
            return
        window, window_seen_at = self.standard_source_windows.get(batch, (None, -1))
        if window != current:
            window_seen_at = control.total_steps
            self.standard_source_windows[batch] = current, window_seen_at
        reports = [row for row in control.batch_reports if row.get("batch_index") == batch]
        if any(row.get("grasp_verified") or row.get("count_verified") for row in reports):
            return
        attempts = [row for row in reports if tuple(row.get("indices") or ()) == current][-3:]
        final_large = control.batch_index == 3 and len(control.batch_sizes) == 4
        repeated_alignment = (
            len({row.get("attempt") for row in attempts}) == 3
            and (recoverable_insertion_failures(attempts) if final_large
                 else all(row.get("reason") in ALIGNMENT_FAILURES for row in attempts))
        )
        retries = [
            event for event in control.recovery_events[-4:]
            if event.get("batch_index") == batch
            and event.get("reason") == "source group unavailable"
            and event.get("start_step", -1) > window_seen_at
        ]
        if not repeated_alignment and len(retries) < 4:
            return
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if (pads.shape != (2,) or not np.isfinite(np.r_[pads, wrist]).all()
                or max(pads) >= .12 or wrist[2] < rim + .014 or observation.get("safety_stop")):
            return

        self.replace_standard_source(helper, observation, protocol_budget, current, {
            "event": "switch_standard_source_after_empty_observations",
            "repeated_alignment": repeated_alignment, "unavailable_group_observations": len(retries),
        }, prefer_recent_source=final_large and repeated_alignment)

    def review_stalled_empty_retreat(self, helper, observation):
        control = helper.control
        if (
            list(control.batch_sizes) != [5, 5, 5, 5] or control.phase_steps < 20
            or control.total_steps - control._last_progress < 25 or observation.get("safety_stop")
            or not control.recovery_events or not control._recovery_waypoints
            or (control._scene.get("held") or {}).get("currently_held") is True
        ):
            return
        recovery = control.recovery_events[-1]
        current = tuple(control.ledger["planned_indices"])
        if (
            recovery.get("type") != "insertion_retreat" or recovery.get("batch_index") != control.batch_index
            or recovery.get("reason") != "push_approach stopped making pose progress" or len(current) != 5
            or (control.batch_index, current) in self.standard_source_reviews
        ):
            return
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        wrist, rotation = control._snapshot_pose(observation)
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12 or wrist[2] < rim + .032:
            return
        changed = self.replace_standard_source(helper, observation, course_max_steps("2x10"), current, {
            "event": "switch_standard_source_after_stalled_empty_retreat",
            "retreat_reason": recovery["reason"], "wrist_above_source_rim_m": float(wrist[2] - rim),
        })
        if changed:
            control._recovery_waypoints.clear()
            control._source_path.clear()
            control._safe_source_high = wrist, rotation

    def replace_standard_source(self, helper, observation, protocol_budget, current, event, *,
                                prefer_recent_source=False):
        control = helper.control
        batch = control.batch_index
        key = batch, current
        self.standard_source_reviews.add(key)
        self.rejected_standard_windows.update(current)
        reserved = set(control.completed_indices) | self.rejected_standard_windows
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                reserved.update(entry["planned_indices"])
        groups = [
            group for group in confirmed_windows(helper.probability, 5, .95)
            if reserved.isdisjoint(group["indices"])
            and tuple(group["indices"]) not in helper.failed_windows
        ]
        if not groups:
            return False
        presence, posture = self.read_source_evidence(observation)
        supported = [
            group for group in groups if min(presence[group["indices"]]) >= .95
            and min(posture[group["indices"]]) >= .95
        ]
        if not supported:
            return False
        column = current[0] // 20 + 1
        chosen = self.recent_successful_source(control, column, supported) if prefer_recent_source else None
        if chosen is None:
            chosen = max(supported, key=lambda group: (
                group["column"] != column,
                float(min(posture[group["indices"]])),
                float(min(presence[group["indices"]])),
            ))
        else:
            event = {**event, "event": "retry_standard_final_packet_in_recent_productive_column"}
        helper.selected[batch] = chosen
        self.standard_source_windows[batch] = tuple(chosen["indices"]), control.total_steps
        self.recovered_standard_source_batches.add(batch)
        previous_budget = control.max_steps
        continuation_budget = max(previous_budget, control.total_steps + RECOVERY_CONTROL_STEPS)
        control.set_budget(min(protocol_budget, continuation_budget))
        control.ledger.update(state="planned", planned_indices=list(chosen["indices"]), recovery_indices=[])
        control._source_memory.pop(batch, None)
        control.source_column = chosen["column"]
        reset_source_observation(control)
        self.emit_neural({
            **event,
            "batch": batch, "previous_indices": list(current), "selected_group": chosen,
            "previous_controller_budget": previous_budget, "controller_budget": control.max_steps,
        })
        return True

    @staticmethod
    def recent_successful_source(control, failed_column, supported):
        previous = next((row for row in reversed(control.batch_reports)
                         if row.get("batch_index") == control.batch_index - 1
                         and row.get("count_verified") is True and row.get("grasp_verified") is True
                         and row.get("release_state") == "valid" and len(row.get("indices", [])) == 5), None)
        if previous is None:
            return None
        column, start = divmod(previous["indices"][0], 20)
        column += 1
        if column == failed_column:
            return None
        matching = [group for group in supported if group["column"] == column]
        return min(matching, key=lambda group: (abs(group["start"] - start), group["start"]), default=None)
