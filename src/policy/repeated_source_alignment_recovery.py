"""Select a fresh upright source window after repeated empty insertion failures."""

import os

import numpy as np

from conditional_posture_reader import ConditionalPostureReader
from corroborated_sparse_inventory import CorroboratedSparseInventory
from deferred_source_trial import ALIGNMENT_FAILURES, reset_source_observation
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from public_controller_readout import policy_controller
from retained_front_grid import FrontGridScope
from slot_presence_reader import SlotPresenceReader
from source_observation_trial import ObservationOnlySourceWindows
from variable_neural_geometry import packet_indices


INSERTION_JAM = "insertion force rose while downward pose progress stopped"


def recoverable_insertion_failures(reports):
    reasons = [report.get("reason") for report in reports]
    if all(reason in ALIGNMENT_FAILURES for reason in reasons):
        return True
    return reasons.count(INSERTION_JAM) >= 2 and all(
        reason == INSERTION_JAM or reason in ALIGNMENT_FAILURES for reason in reasons
    )


class RepeatedSourceAlignmentRecovery(CorroboratedSparseInventory):
    alignment_windows = None

    def start(self, observation):
        self.alignment_reviews = set()
        self.alignment_readers = None
        super().start(observation)
        self.alignment_endpoints = getattr(self.occupancy_reader, "last_endpoints", None)

    def act(self, observation, task=""):
        control = policy_controller(self)
        if (
            control is not None and not self.variable_branch and len(control.slots) == 20
            and list(control.batch_sizes) == [5, 5, 5, 5] and control.batch_index > 0
            and getattr(control, "explicit_packet_adapter", None) is None
            and control.stage == "SELECT" and control.phase_steps <= 2
            and control.remaining_steps >= 300
            and control.ledger["state"] == "recovery_needed"
            and not getattr(control, "_carrying_recovery", False)
            and not any(control.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
        ):
            self.review_repeated_alignment(control, observation)
        return super().act(observation, task)

    def review_repeated_alignment(self, control, observation):
        batch = control.batch_index
        current = packet_indices(control)
        if len(current) != 5 or self.alignment_endpoints is None:
            return
        reports = [row for row in control.batch_reports if row.get("batch_index") == batch]
        recent = reports[-3:]
        if (
            len(recent) != 3 or len({row.get("attempt") for row in recent}) != 3
            or any(row.get("grasp_verified") for row in reports)
            or any(tuple(row.get("indices") or ()) != current for row in recent)
            or not recoverable_insertion_failures(recent)
        ):
            return
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        source_rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if (not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12
                or wrist[2] < source_rim + .014 or observation.get("safety_stop")):
            return
        key = batch, current, recent[-1]["attempt"]
        if key in self.alignment_reviews:
            return
        self.alignment_reviews.add(key)

        presence, posture = self.read_source_evidence(observation)
        if min(posture[list(current)]) > .20:
            return
        initial = next(row["probability"] for row in self.events
                       if row.get("event") == "initial_rgb_source_occupancy")
        occupied = set(control.completed_indices) | set(current)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                occupied.update(entry["planned_indices"])
        for row in reports:
            occupied.update(row.get("indices") or ())

        groups = []
        for group in confirmed_windows(initial, 5, .95):
            slots = group["indices"]
            if group["column"] == current[0] // 20 + 1 or occupied.intersection(slots):
                continue
            present, upright = float(min(presence[slots])), float(min(posture[slots]))
            if present >= .95 and upright >= .95:
                groups.append(({**group, "confidence": min(present, upright)}, present, upright))
        if not groups:
            return
        replacement, present, upright = max(groups, key=lambda item: item[0]["confidence"])
        retry = self.observation_retry
        if retry is not None and retry.control is control:
            helper = retry.helper
        else:
            if self.alignment_windows is None:
                self.alignment_windows = ObservationOnlySourceWindows(control, initial, self.emit_neural)
            helper = self.alignment_windows
        helper.selected[batch] = replacement
        control.ledger.update(state="planned", planned_indices=list(replacement["indices"]), recovery_indices=[])
        control._source_memory.pop(batch, None)
        control.source_column = replacement["column"]
        reset_source_observation(control)
        self.emit_neural({
            "event": "switch_after_repeated_upright_source_alignment_failure",
            "batch": batch, "previous_indices": list(current), "selected_group": replacement,
            "fresh_presence_min": present, "fresh_upright_min": upright,
            "failed_attempts": [row["attempt"] for row in recent],
            "failed_reasons": [row["reason"] for row in recent],
        })

    def read_source_evidence(self, observation):
        if self.alignment_readers is None:
            grid = os.environ["A3_SOURCE_GRID_WEIGHTS"]
            self.alignment_readers = (
                SlotPresenceReader(os.environ["A3_SOURCE_SLOT_WEIGHTS"], grid),
                ConditionalPostureReader(os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"], grid),
            )
        values = []
        for reader in self.alignment_readers:
            scope = FrontGridScope(reader, self.alignment_endpoints)
            try:
                values.append(reader.read(observation))
            finally:
                scope.restore()
        return values

    def restore_alignment_windows(self):
        if self.alignment_windows is not None:
            self.alignment_windows.restore()
            self.alignment_windows = None

    def reset(self, context):
        self.restore_alignment_windows()
        super().reset(context)

    def close(self):
        self.restore_alignment_windows()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(RepeatedSourceAlignmentRecovery)
