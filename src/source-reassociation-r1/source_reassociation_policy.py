"""Replan one ungrasped small-box packet after repeated measured gap failures."""

import numpy as np
import source_xy_policy as source_xy
from bounded_payload_policy import BoundedPayloadDiagnostic
from bounded_payload_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from source_xy_prior import SourceXYPrior
from variable_neural_geometry import packet_indices

__all__ = ["make_candidate", "make_control"]

GAP_FAILURE = "fresh measured gap needs source reassociation at a reached high pose"
MIN_GAP_REJECTIONS = 2
MIN_REMAINING_STEPS = 300
MIN_VIEW_DISTANCE_M = 0.06
MAX_COMPLETED_PRESENCE = 0.05


def alternative_source(helper, adapter, ids, presence, upright, endpoints, observation):
    """Choose a same-size fresh RGB window disjoint from all other reservations."""
    control = helper.control
    excluded = set(ids) | set(control.completed_indices)
    for batch, operation in enumerate(adapter.operations):
        if batch != control.batch_index:
            excluded.update(operation["source"]["indices"])
    if any(presence[index] > MAX_COMPLETED_PRESENCE for index in control.completed_indices):
        return None
    if (min(presence[list(ids)]) >= helper.presence_threshold
            and min(upright[list(ids)]) >= helper.upright_threshold):
        return None

    count = len(ids)
    view_xy = np.asarray(observation["observation.eef_pose"])[:2]
    candidates = []
    for column in range(1, 5):
        for start in range(21 - count):
            first = (column - 1) * 20 + start
            window = list(range(first, first + count))
            if excluded.intersection(window):
                continue
            min_presence = float(min(presence[window]))
            min_upright = float(min(upright[window]))
            if min_presence < helper.presence_threshold or min_upright < helper.upright_threshold:
                continue
            xy = grid_group_xy(endpoints, column, start, count, 0.0088333333333333)
            distance = float(np.linalg.norm(view_xy - xy))
            if distance < MIN_VIEW_DISTANCE_M:
                continue
            source = {"indices": window, "column": column, "start": start,
                      "confidence": min_presence}
            # Prefer evidence of upright posture, then the nearest eligible source view.
            candidates.append(((-min_upright, distance, first), source))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def replace_source(helper, adapter, source, observation, endpoints, presence, upright):
    """Commit synchronized planner, ledger, and geometry state after refresh admits it."""
    control = helper.control
    operation = adapter.operation()
    old_source = operation["source"]
    old_ids = control.ledger["planned_indices"]
    operation["source"] = source
    control.ledger["planned_indices"] = list(source["indices"])
    try:
        accepted = helper.refresh(observation, endpoints, presence, upright)
    except Exception:
        operation["source"] = old_source
        control.ledger["planned_indices"] = old_ids
        raise
    if not accepted:
        operation["source"] = old_source
        control.ledger["planned_indices"] = old_ids
        return False
    control.source_column = source["column"]
    control.ledger["state"] = "planned"
    control.ledger["recovery_indices"] = []
    control._source_memory.pop(control.batch_index, None)
    control._alignment_geometry = None
    control._source_reassociation_pending = None
    control._e_source_view_required = True
    source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
    return True


class SourceReassociationDiagnostic(BoundedPayloadDiagnostic):
    def start(self, observation):
        self.reassociation_checked = set()
        self.reassociation_committed = False
        super().start(observation)
        self.emit_neural({
            "event": "declare_gap_source_reassociation",
            "enabled": self.variable_branch and len(self.inner.controller.slots) == 10,
            "minimum_gap_rejections": MIN_GAP_REJECTIONS,
            "maximum_replans_per_episode": 1,
        })

    def maybe_refresh_source(self, observation):
        if self.try_reassociate_source(observation):
            return
        super().maybe_refresh_source(observation)

    def try_reassociate_source(self, observation):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None or self.reassociation_committed:
            return False
        control = helper.control
        if (len(control.slots) != 10 or control.stage != "SELECT"
                or control.current_report is not None
                or control._source_view_active_packet is not None
                or control.remaining_steps < MIN_REMAINING_STEPS
                or any(control.ledger.get(name) for name in (
                    "held_indices", "taken_indices", "extracted_candidate_indices",
                ))
                or not helper.can_refresh(observation)):
            return False
        ids = packet_indices(control)
        reports = [report for report in control.batch_reports
                   if report["batch_index"] == control.batch_index]
        if any(report.get("grasp_verified") for report in reports):
            return False
        rejects = [report for report in reports
                   if tuple(report["indices"]) == ids and report.get("reason") == GAP_FAILURE]
        key = control.batch_index, ids, len(rejects)
        if len(rejects) < MIN_GAP_REJECTIONS or key in self.reassociation_checked:
            return False
        self.reassociation_checked.add(key)

        presence = self.occupancy_reader.read(observation)
        upright = self.conditional_reader.read(observation)
        endpoints = self.occupancy_reader.last_endpoints
        if not np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6):
            raise ValueError("Public source models disagree on grid coordinates")
        adapter = control.explicit_packet_adapter
        candidate = alternative_source(helper, adapter, ids, presence, upright, endpoints, observation)
        if candidate is None:
            return False
        if not replace_source(helper, adapter, candidate, observation, endpoints, presence, upright):
            return False

        self.reassociation_committed = True
        images = self.preserve_refresh_rgb(observation, f"reassociated-b{control.batch_index}")
        self.emit_neural({
            "event": "reassociate_after_measured_source_gap",
            "batch": control.batch_index,
            "controller_step": control.total_steps,
            "rejected_indices": list(ids),
            "gap_rejections": len(rejects),
            "new_source": candidate,
            "presence_min": min(presence[candidate["indices"]]).item(),
            "upright_min": min(upright[candidate["indices"]]).item(),
            "images": images,
        })
        return True


def make_candidate():
    install_base_geometry_hook()
    return configured(SourceReassociationDiagnostic)
