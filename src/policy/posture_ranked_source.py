"""Prefer an upright neighbor inside the already selected retry column."""

import math
import os

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from occupancy_runtime import SourceOccupancyReader
from upright_grid_runtime import UprightGridReader


def upright_neighbor(selected, candidates, posture, unavailable, rejected):
    if len(posture) != 80 or not all(math.isfinite(value) for value in posture):
        return None
    if min(posture[slot] for slot in selected["indices"]) >= .95:
        return None

    eligible = []
    for group in candidates:
        delta = abs(selected["start"] - group["start"])
        slots = tuple(group["indices"])
        if (group["column"] == selected["column"] and 0 < delta <= 2
                and slots not in rejected and not unavailable.intersection(slots)
                and min(posture[slot] for slot in slots) >= .95):
            eligible.append((delta, group["start"], group))
    return min(eligible, key=lambda item: item[:2])[2] if eligible else None


class PostureRankedSourcePolicy(CombinedRecoveryPolicy):
    def emit_observation_retry(self, event):
        if event["event"] == "retry_after_public_source_observation_loop":
            event = self.prefer_upright_neighbor(event)
        super().emit_observation_retry(event)

    def prefer_upright_neighbor(self, event):
        retry = self.observation_retry
        control = retry.control
        if not self.variable_branch or len(control.slots) != 20:
            return event
        posture = next((row.get("conditional_upright") for row in self.events
                        if row.get("event") == "initial_public_variable_conditional_posture"
                        and row.get("enabled")), None)
        if posture is None:
            return event

        selected = event["selected_group"]
        batch = control.batch_index
        unavailable = set(control.completed_indices)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                unavailable.update(entry["planned_indices"])
        replacement = upright_neighbor(
            selected, confirmed_windows(retry.helper.probability, 5, .95), posture,
            unavailable, retry.helper.failed_windows,
        )
        if replacement is None:
            return event

        # The parent emits immediately after writing the new plan, before acting.
        retry.helper.selected[batch] = replacement
        control.ledger["planned_indices"] = list(replacement["indices"])
        self.emit_neural({
            "event": "prefer_upright_neighbor_source_window",
            "batch": batch,
            "original_group": selected,
            "replacement": replacement,
            "minimum_posture": float(min(posture[slot] for slot in replacement["indices"])),
        })
        return {**event, "selected_group": replacement}


def make_candidate():
    install_base_geometry_hook()
    return configured(PostureRankedSourcePolicy)


class ReviewedSourceRetryPolicy(PostureRankedSourcePolicy):
    """Continue in a previously productive column after a stalled cross-column return."""

    review_readers = None

    def prefer_upright_neighbor(self, event):
        reviewed = self.review_retry_window(event)
        return reviewed if reviewed is not None else super().prefer_upright_neighbor(event)

    def review_retry_window(self, event):
        retry = self.observation_retry
        control = retry.control
        batch = control.batch_index
        if not self.variable_branch or len(control.slots) != 20 or batch == 0:
            return None
        last_completion = next((
            row for row in reversed(self.events)
            if row.get("event") == "public_placement_ledger_continuity"
            and row["batch_index"] == batch - 1
        ), None)
        if last_completion is None:
            return None
        completed = last_completion["planned_indices"]
        if len(completed) != 5 or not set(completed).issubset(control.completed_indices):
            return None
        column = completed[0] // 20 + 1
        failed = event["previous_indices"]
        if not failed or failed[0] // 20 + 1 == column:
            return None

        unavailable = set(control.completed_indices)
        unavailable.update(slot for window in retry.helper.failed_windows for slot in window)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                unavailable.update(entry["planned_indices"])
        candidates = [
            group for group in confirmed_windows(retry.helper.probability, 5, .95)
            if group["column"] == column and not unavailable.intersection(group["indices"])
        ]
        if not candidates or control._obs is None:
            return None
        if self.review_readers is None:
            self.review_readers = (
                SourceOccupancyReader(os.environ["A3_SOURCE_OCCUPANCY_WEIGHTS"]),
                UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"]),
            )
        presence, upright = (reader.read(control._obs) for reader in self.review_readers)
        last_start = completed[0] % 20
        candidates.sort(key=lambda group: abs(group["start"] - last_start))
        for replacement in candidates:
            slots = replacement["indices"]
            presence_min = float(min(presence[slots]))
            upright_min = float(min(upright[slots]))
            if presence_min >= .95 and upright_min >= .99:
                retry.helper.selected[batch] = replacement
                control.ledger["planned_indices"] = list(slots)
                self.emit_neural({
                    "event": "review_disjoint_retry_in_productive_source_column",
                    "batch": batch,
                    "previous_successful_indices": completed,
                    "failed_indices": failed,
                    "replacement": replacement,
                    "fresh_presence_min": presence_min,
                    "independent_upright_min": upright_min,
                })
                return {**event, "selected_group": replacement}
        return None


def make_reviewed_candidate():
    install_base_geometry_hook()
    return configured(ReviewedSourceRetryPolicy)
