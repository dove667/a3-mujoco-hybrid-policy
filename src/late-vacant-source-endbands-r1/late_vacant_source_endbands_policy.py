"""Measure the final sparse pair from an untouched source column."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from vacant_source_endbands_policy import (
    ALIGNMENT_STAGES,
    VacantSourceEndBands,
    VacantSourceEndBandsDiagnostic,
    make_control,
    rgb_support,
)
from registered_posture_policy import RegisteredPostureDiagnostic
from variable_neural_geometry import CONTACT_STAGES, packet_indices


class LateVacantSourceEndBands(VacantSourceEndBands):
    def __init__(self, controller, vision, reader, initial_presence, initial_grid, emit):
        super().__init__(controller, vision, reader, initial_presence, initial_grid, emit)
        self.touched_columns = set()
        self.original_act = controller.act
        self.act_hook = self.act
        controller.act = self.act_hook

    def restore(self):
        if self.control.act is not self.act_hook:
            raise ValueError("Unexpected late source controller wrapper")
        super().restore()
        self.control.act = self.original_act

    def act(self, observation, scene):
        control = self.control
        ids = packet_indices(control)
        if ids and control.stage in CONTACT_STAGES | {"PUSH", "PUSH_CONFIRM"}:
            pads = np.asarray(observation["observation.force"])[12:14]
            if (control.stage in {"DESCEND", "CLOSE", "PUSH", "PUSH_CONFIRM"}
                    or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= 0.12):
                self.touched_columns.add(ids[0] // 20 + 1)
        return self.original_act(observation, scene)

    def eligible_window(self, observation, group, request):
        control = self.control
        operations = control.explicit_packet_adapter.operations
        last = len(operations) - 1
        ids = packet_indices(control)
        if (last < 2 or control.batch_index != last or len(control.slots) != 10
                or control.explicit_packet_adapter.initial_count != 0
                or not ids or len(ids) != 2 or ids[-1] % 20 == 19
                or tuple(operations[last]["source"]["indices"]) != ids
                or request.get("stage", "").upper() not in ALIGNMENT_STAGES
                or request.get("count") != 2
                or request.get("source_start_index") != ids[0] % 20
                or tuple(group.get("indices", ())) != ids
                or control._alignment_attempt_views < 1
                or getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(key) for key in
                       ("held_indices", "taken_indices", "extracted_candidate_indices"))):
            return None
        column = ids[0] // 20 + 1
        if (request.get("source_column") != column or column in self.touched_columns
                or any(op["source"]["column"] == column for op in operations[:last])):
            return None
        released = {
            report["batch_index"] for report in control.batch_reports
            if report.get("release_state") == "valid" and report.get("bilateral_contact_cleared")
            and report.get("actual_opening_reached")
        }
        if not released.issuperset(range(last)):
            return None
        pads = np.asarray(observation["observation.force"])[12:14]
        if pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= 0.12:
            return None
        return ids if rgb_support(self.initial_presence, ids, ids[-1] + 1) else None


class LateVacantSourceEndBandsDiagnostic(VacantSourceEndBandsDiagnostic):
    def start(self, observation):
        RegisteredPostureDiagnostic.start(self, observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = LateVacantSourceEndBands(
                geometry.control, self.inner.vision, self.occupancy_reader,
                geometry.presence, geometry.endpoints, self.emit_neural,
            )


def make_candidate():
    install_base_geometry_hook()
    return configured(LateVacantSourceEndBandsDiagnostic)
