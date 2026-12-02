"""Observe source vacancy around a real release without modifying controls."""

from hashlib import sha256

import numpy as np
import torch

from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r2 import FrozenIntegratedSmallRimDiagnostic
from multitarget_policy import configured
from public_controller_readout import policy_controller
from source_vacancy_confirmation import COLUMN_SIZE, ReleaseVacancyEvidence


FRONT_IMAGE = "observation.images.front"
RELEASE_STAGES = {"RETRACT", "VERIFY"}
VIEW_SPACING_STEPS = 6
MAX_RELEASE_VIEWS = 6


@torch.inference_mode()
def fixed_scores(reader, image, endpoints):
    patches, validity, _ = reader.sampler.sample(image, endpoints)
    tensor = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
    scores = reader.model(tensor).sigmoid().numpy()
    scores[validity < .95] = .5
    return scores


def _true_flag(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def verified_first_release(reports):
    """Use the controller's independent count, grasp and release evidence."""
    return any(
        row.get("batch_index") == 0 and _true_flag(row.get("grasp_verified"))
        and _true_flag(row.get("count_verified")) and row.get("observed_held_count") == 5
        and row.get("release_state") == "valid" and _true_flag(row.get("actual_opening_reached"))
        and _true_flag(row.get("bilateral_contact_cleared"))
        for row in reports
    )


class SourceVacancyReadoutDiagnosticR2(FrozenIntegratedSmallRimDiagnostic):
    def reset(self, context):
        super().reset(context)
        self.vacancy_evidence = None
        self.vacancy_finalized = False
        self.vacancy_grid = None
        self.vacancy_column = None

    def act(self, observation, task=""):
        self.observe_release_vacancy(observation)
        return super().act(observation, task)

    def observe_release_vacancy(self, observation):
        if not self.started or self.vacancy_finalized:
            return
        control = policy_controller(self)
        if (control is None or self.variable_branch or len(control.slots) != 20
                or list(control.batch_sizes) != [5] * 4):
            return
        if self.vacancy_evidence is None:
            grid = next((row for row in self.events
                         if row.get("event") == "initial_public_neural_source_geometry"), None)
            if (control.batch_index != 0 or grid is None or grid.get("endpoints") is None
                    or grid.get("presence") is None):
                return
            planned = list(control.batch_ledger[0]["planned_indices"])
            if len(planned) != 5 or planned[0] // COLUMN_SIZE != planned[-1] // COLUMN_SIZE:
                return
            column = planned[0] // COLUMN_SIZE
            self.vacancy_column = column
            self.vacancy_grid = np.asarray(grid["endpoints"], dtype=float)
            first = column * COLUMN_SIZE
            baseline = tuple(grid["presence"][first:first + COLUMN_SIZE])
            self.vacancy_evidence = ReleaseVacancyEvidence((0, baseline), tuple(i - first for i in planned))

        if control.batch_index == 0 and control.stage in RELEASE_STAGES:
            self.record_vacancy_image(observation)
        elif control.batch_index == 1:
            self.finalize_vacancy_readout(control)

    def record_vacancy_image(self, observation):
        evidence = self.vacancy_evidence
        motor = len(self.executed_actions)
        if len(evidence.frames) >= MAX_RELEASE_VIEWS or (
                evidence.frames and motor - evidence.frames[-1][0] < VIEW_SPACING_STEPS):
            return
        pads = np.asarray(observation["observation.force"])[12:14]
        image = observation.get(FRONT_IMAGE)
        if image is None or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= .12:
            return
        digest = sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
        if digest in evidence.image_digests:
            return
        scores = fixed_scores(self.occupancy_reader, image, self.vacancy_grid)
        start = self.vacancy_column * COLUMN_SIZE
        evidence.record((motor, scores[start:start + COLUMN_SIZE]), digest)

    def finalize_vacancy_readout(self, control):
        evidence = self.vacancy_evidence
        self.vacancy_finalized = True
        start = self.vacancy_column * COLUMN_SIZE
        stop = start + COLUMN_SIZE
        upcoming, reserved = [], set()
        last = evidence.planned[-1]
        for entry in control.batch_ledger[1:]:
            indices = entry["planned_indices"]
            local = tuple(i - start for i in indices if start <= i < stop)
            if local and len(local) == len(indices) and local[0] == last + 1:
                upcoming.append(local)
                last = local[-1]
            else:
                reserved.update(local)
        released = verified_first_release(control.batch_reports)
        proposal = evidence.proposal(released, upcoming, reserved)
        self.emit_neural({
            "event": "public_release_source_vacancy_readout",
            "source_column": self.vacancy_column + 1,
            "release_verified": released,
            "observation_motors": [motor for motor, _ in evidence.frames],
            "current_public_reservations": [list(entry["planned_indices"]) for entry in control.batch_ledger],
            "proposed_local_shift": proposal,
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceVacancyReadoutDiagnosticR2)
