"""Reobserve a sparse remainder at the source lattice seen before any transfer."""

import os

import numpy as np
import source_xy_policy as source_xy

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from retained_front_grid import FrontGridScope
from slot_presence_reader import SlotPresenceReader
from source_xy_prior import SourceXYPrior
from sparse_opening_neighbor_clearance import SparseOpeningNeighborClearance
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


class SparseRetainedSourceGrid(SparseOpeningNeighborClearance):
    retained_source_grid = None
    retained_presence_reader = None
    retained_upright_reader = None

    def reset(self, context):
        self.retained_source_grid = None
        self.retained_presence_reader = None
        self.retained_upright_reader = None
        super().reset(context)

    def start(self, observation):
        self.retained_source_grid = None
        self.retained_presence_reader = None
        self.retained_upright_reader = None
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None or self.neighbor_servo is None:
            return
        operations = helper.control.explicit_packet_adapter.operations
        planned = [slot for row in operations for slot in row["source"]["indices"]]
        if len(planned) == 20 and set(planned) == set(np.flatnonzero(helper.presence >= .95)):
            self.retained_source_grid = helper.endpoints.copy()

    def maybe_refresh_source(self, observation):
        super().maybe_refresh_source(observation)
        if self.retained_source_grid is not None and self.preserved_neighbors:
            self.recheck_sparse_remainder(observation)

    def recheck_sparse_remainder(self, observation):
        helper = self.variable_geometry_helper
        if helper.last_refresh_rejection not in (
            "planned_presence_or_posture_uncertain", "completed_source_still_predicted_present",
        ):
            return
        control = helper.control
        batch = control.batch_index
        if (
            batch < 3 or control.stage != "SELECT" or control.current_report is not None
            or observation.get("safety_stop") or not helper.can_refresh(observation)
            or any(control.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
        ):
            return
        motor = len(self.executed_actions)
        rejection = next((row for row in reversed(self.events)
                          if row.get("event") == "reject_public_variable_source_refresh"
                          and row.get("batch") == batch and row.get("motor_index") == motor), None)
        if rejection is None:
            return
        shift = np.asarray(rejection["endpoints"], dtype=float) - self.retained_source_grid
        grid_movement = float(np.max(np.linalg.norm(shift.reshape(2, 2), axis=1)))
        if not np.isfinite(grid_movement) or grid_movement > .035:
            return

        operations = control.explicit_packet_adapter.operations
        current = packet_indices(control)
        remaining = {slot for row in operations[batch:] for slot in row["source"]["indices"]}
        if (
            not current or current != tuple(operations[batch]["source"]["indices"])
            or not 1 <= len(remaining) <= 6
        ):
            return
        previous = {
            (row["batch_index"], tuple(row.get("indices") or ()))
            for row in control.batch_reports if row.get("release_state") == "valid"
            and bool(row.get("grasp_verified")) and bool(row.get("count_verified"))
            and bool(row.get("actual_opening_reached"))
            and row.get("observed_held_count") == len(row.get("indices") or ())
        }
        if any((index, tuple(row["source"]["indices"])) not in previous
               for index, row in enumerate(operations[:batch])):
            return

        if self.retained_presence_reader is None:
            self.retained_presence_reader = SlotPresenceReader(
                os.environ["A3_SOURCE_SLOT_WEIGHTS"], os.environ["A3_SOURCE_GRID_WEIGHTS"],
            )
            self.retained_upright_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        scope = FrontGridScope(self.retained_presence_reader, self.retained_source_grid)
        try:
            presence = np.asarray(self.retained_presence_reader.read(observation), dtype=float)
        finally:
            scope.restore()
        if (
            min(presence[sorted(remaining)]) < .95
            or max(presence[sorted(set(range(80)) - remaining)]) > .05
        ):
            return
        upright = np.asarray(self.retained_upright_reader.read(observation), dtype=float)
        if min(upright[list(current)]) < helper.upright_threshold:
            return
        if helper.refresh(observation, self.retained_source_grid, presence, upright):
            source_xy.ACTIVE_PRIOR = SourceXYPrior(self.retained_source_grid, presence)
            self.emit_neural({
                "event": "recover_sparse_remaining_source_on_initial_grid",
                "batch": batch, "current_slots": list(current), "remaining_slots": sorted(remaining),
                "new_grid_offset_m": grid_movement,
                "minimum_remaining_presence": float(min(presence[sorted(remaining)])),
                "minimum_current_upright": float(min(upright[list(current)])),
            })


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseRetainedSourceGrid)
