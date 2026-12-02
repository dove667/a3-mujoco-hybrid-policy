"""Install one public, non-overlapping split after repeated large-box gap rejection."""

import copy

import numpy as np
import source_xy_policy as source_xy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control
from source_reassociation_policy import GAP_FAILURE
from source_xy_prior import SourceXYPrior
from variable_packet_controller import _validated_operations, nominal_target_grid
from variable_neural_geometry import packet_indices

from large_gap_packet_split import propose_split


MIN_GAP_REJECTIONS = 2
MIN_REMAINING_STEPS = 400
SPLIT_CONFIDENCE = .99


def install_split(helper, replacements, observation, endpoints, presence, upright):
    control = helper.control
    adapter = control.explicit_packet_adapter
    batch = control.batch_index
    old_operations = adapter.operations
    old_ledger = control.batch_ledger
    old_sizes = control.batch_sizes
    remaining = old_ledger[batch + 1:]
    if not remaining or any(entry["state"] != "planned" or entry["attempts"] for entry in remaining):
        return False

    operations = _validated_operations(
        control, old_operations[:batch] + replacements + old_operations[batch + 1:],
        adapter.initial_count,
    )
    entries = []
    for index, operation in enumerate(replacements, start=batch):
        entry = copy.deepcopy(remaining[0])
        count = operation["count"]
        entry.update(batch_index=index, planned_count=count,
                     planned_indices=list(operation["source"]["indices"]),
                     held_batch_association_interval=[0, count])
        entries.append(entry)
    entries[0]["attempts"] = old_ledger[batch]["attempts"]
    future = [{**entry, "batch_index": entry["batch_index"] + 1} for entry in remaining]

    control.batch_ledger = old_ledger[:batch] + entries + future
    control.batch_sizes = [operation["count"] for operation in operations]
    adapter.operations = operations
    accepted = False
    try:
        accepted = helper.refresh(observation, endpoints, presence, upright)
    finally:
        if not accepted:
            control.batch_ledger = old_ledger
            control.batch_sizes = old_sizes
            adapter.operations = old_operations
    if not accepted:
        return False

    control.source_column = operations[batch]["source"]["column"]
    control._source_memory.pop(batch, None)
    control._alignment_geometry = None
    control._source_reassociation_pending = None
    control._e_source_view_required = True
    source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
    return True


class LargeGapSplitDiagnostic(RegisteredPostureDiagnostic):
    def start(self, observation):
        self.split_completed = False
        self.last_split_check = None
        super().start(observation)

    def maybe_refresh_source(self, observation):
        if not self.try_gap_split(observation):
            super().maybe_refresh_source(observation)

    def try_gap_split(self, observation):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None or self.split_completed:
            return False
        control = helper.control
        if (len(control.slots) != 20 or control.batch_index < 1 or control.stage != "SELECT"
                or control.current_report is not None or control.remaining_steps < MIN_REMAINING_STEPS
                or getattr(control, "_source_view_active_packet", None) is not None
                or any(control.ledger.get(key) for key in
                       ("held_indices", "taken_indices", "extracted_candidate_indices"))
                or not helper.can_refresh(observation)):
            return False

        batch = control.batch_index
        ids = packet_indices(control)
        reports = [row for row in control.batch_reports if row["batch_index"] == batch]
        rejects = [row for row in reports if row.get("reason") == GAP_FAILURE
                   and tuple(row["indices"]) == ids]
        key = (batch, len(rejects))
        if (ids is None or len(ids) != 5 or len(rejects) < MIN_GAP_REJECTIONS
                or self.last_split_check == key or any(row.get("grasp_verified") for row in reports)):
            return False
        self.last_split_check = key

        presence = self.occupancy_reader.read(observation)
        upright = self.conditional_reader.read(observation)
        endpoints = self.occupancy_reader.last_endpoints
        if not np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6):
            raise ValueError("Public source readers disagree on the grid")
        if (min(presence[list(ids)]) >= helper.presence_threshold
                and min(upright[list(ids)]) >= helper.upright_threshold):
            return False
        adapter = control.explicit_packet_adapter
        replacements = propose_split(adapter.operations, batch, nominal_target_grid(control),
                                     presence, upright, SPLIT_CONFIDENCE)
        if replacements is None or not install_split(
                helper, replacements, observation, endpoints, presence, upright):
            return False

        self.split_completed = True
        self.emit_neural({
            "event": "split_large_packet_after_measured_gap", "batch": batch,
            "controller_step": control.total_steps, "old_source": list(ids),
            "gap_rejections": len(rejects), "replacements": replacements,
            "images": self.preserve_refresh_rgb(observation, f"large-split-b{batch}"),
        })
        return True


def make_candidate():
    install_base_geometry_hook()
    return configured(LargeGapSplitDiagnostic)
