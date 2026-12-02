"""Request a new source view after repeated failures and fresh evidence of a missing slot."""

import numpy as np
import source_xy_policy as source_xy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_reassociation_policy import GAP_FAILURE
from source_x_bound import grid_group_xy
from source_xy_prior import SourceXYPrior
from stable90_policy import Stable90Diagnostic, make_candidate as make_control
from variable_neural_geometry import packet_indices

ALIGN_FAILURE = "local group remains unobserved after distinct near views"
MIN_FAILED_ATTEMPTS = 3
MIN_VIEW_DISTANCE_M = .04


def select_replacement(current, reserved, initial, fresh, endpoints, wrist_xy, blocked=()):
    if min(fresh[list(current)]) >= .05:
        return None
    original = set(current)
    candidates = []
    count = len(current)
    for column in range(1, 5):
        if column in blocked:
            continue
        for start in range(21 - count):
            first = 20 * (column - 1) + start
            ids = list(range(first, first + count))
            if reserved.intersection(ids) or original.intersection(ids):
                continue
            confidence = min(float(min(initial[ids])), float(min(fresh[ids])))
            if confidence < .95:
                continue
            xy = grid_group_xy(endpoints, column, start, count, .0088333333333333)
            distance = float(np.linalg.norm(wrist_xy - xy))
            if distance >= MIN_VIEW_DISTANCE_M:
                candidates.append(((-confidence, distance, first), {
                    "column": column, "start": start, "indices": ids, "confidence": confidence,
                }))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


class MissingSourceDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        super().start(observation)
        self.missing_window_tried = False
        self.last_missing_window_read = -100

    def maybe_refresh_source(self, observation):
        if not self.try_missing_source(observation):
            super().maybe_refresh_source(observation)

    def try_missing_source(self, observation):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None or self.missing_window_tried or helper.active is not None:
            return False
        control = helper.control
        if (control.stage != "SELECT" or control.current_report is not None
                or getattr(control, "_source_view_active_packet", None) is not None
                or getattr(control, "_carrying_recovery", False)
                or control.remaining_steps < 300
                or control.total_steps - self.last_missing_window_read < 15
                or any(control.ledger.get(k) for k in (
                    "held_indices", "taken_indices", "extracted_candidate_indices"))):
            return False
        ids = packet_indices(control)
        if ids is None:
            return False
        reports = [r for r in control.batch_reports if r["batch_index"] == control.batch_index]
        recent = reports[-MIN_FAILED_ATTEMPTS:]
        if (len(recent) != MIN_FAILED_ATTEMPTS or len({r["attempt"] for r in recent}) != MIN_FAILED_ATTEMPTS
                or any(tuple(r["indices"]) != ids or r.get("reason") not in (ALIGN_FAILURE, GAP_FAILURE)
                       for r in recent)
                or any(r.get("grasp_verified") or r.get("count_verified") for r in reports)):
            return False
        pose = np.asarray(observation["observation.eef_pose"])[:3]
        pads = np.asarray(observation["observation.force"])[12:14]
        above_source = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        if not np.isfinite(np.r_[pose, pads]).all() or max(pads) >= .12 or pose[2] < above_source:
            return False
        adapter = control.explicit_packet_adapter
        reserved = set(control.completed_indices)
        for index, operation in enumerate(adapter.operations):
            if index != control.batch_index:
                reserved.update(operation["source"]["indices"])

        # Read the current front camera at the previously accepted source grid.
        self.last_missing_window_read = int(control.total_steps)
        reader = self.occupancy_reader
        front = observation["observation.images.front"]
        patches, validity, _ = reader.sampler.sample(front, helper.endpoints)
        fresh = self.read_missing_source_scores(reader, patches, validity)
        replacement = select_replacement(ids, reserved, helper.presence, fresh, helper.endpoints,
                                         pose[:2], helper.blocked_columns)
        if replacement is None:
            return False

        adapter.operation()["source"] = replacement
        control.source_column = replacement["column"]
        control.ledger.update(planned_indices=list(replacement["indices"]), state="planned", recovery_indices=[])
        control._source_memory.pop(control.batch_index, None)
        control._alignment_geometry = None
        control._source_reassociation_pending = None
        control._e_source_view_required = True
        source_xy.ACTIVE_PRIOR = SourceXYPrior(helper.endpoints, fresh)
        self.missing_window_tried = True
        self.emit_neural({
            "event": "request_alternate_view_after_missing_source_window",
            "controller_step": control.total_steps, "batch": control.batch_index,
            "original_indices": list(ids), "replacement": replacement,
            "original_fresh_presence_min": float(min(fresh[list(ids)])),
            "failed_attempts": [r["attempt"] for r in recent],
        })
        return True

    @staticmethod
    def read_missing_source_scores(reader, patches, validity):
        import torch

        with torch.inference_mode():
            inputs = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
            scores = reader.model(inputs).sigmoid().numpy()
        if scores.shape != (80,) or not np.isfinite(scores).all():
            raise ValueError("Invalid public source presence scores")
        scores[validity < .95] = .5
        return scores


def make_candidate():
    install_base_geometry_hook()
    return configured(MissingSourceDiagnostic)
