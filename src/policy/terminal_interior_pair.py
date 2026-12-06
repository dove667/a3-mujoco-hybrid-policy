"""Stage an isolated final interior pair above its observed source pose."""

import copy
import os

import numpy as np

from deferred_source_trial import SOURCE_SLOT_PITCH_M
from retained_front_grid import FrontGridScope
from source_x_bound import grid_group_xy
from terminal_sparse_pair_descent import certify_source_grasp_path, front_grid_source_box
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices
from controllers.two5_source1.e_source_view import SourceViewPlanner
from controllers.two5_source1.geometry.rule_controller import opening_from_gap


class TerminalInteriorPair:
    interior_pair_lattice = None

    def reset(self, context):
        self.interior_pair_lattice = None
        self.interior_pair_reader = None
        self.interior_pair_staged = False
        self.interior_pair_review_step = -10
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None or len(geometry.control.slots) != 10:
            return
        adapter = geometry.control.explicit_packet_adapter
        packets = adapter.operations
        last = packets[-1]["source"]
        planned = {i for packet in packets for i in packet["source"]["indices"]}
        if (adapter.initial_count or len(planned) != 10 or packets[-1]["count"] != 2
                or last["column"] not in (2, 3)
                or planned != set(np.flatnonzero(geometry.presence >= .95))):
            return
        self.interior_pair_lattice = geometry.endpoints.copy()

    def act(self, observation, task=""):
        if self.interior_pair_lattice is not None and not self.interior_pair_staged:
            self.review_interior_pair(observation)
        return super().act(observation, task)

    def review_interior_pair(self, observation):
        geometry = self.variable_geometry_helper
        control = geometry.control
        adapter = control.explicit_packet_adapter
        report = control.current_report or {}
        batch = control.batch_index
        if (batch != len(adapter.operations) - 1 or report.get("attempt") != 1
                or control.stage not in ("ALIGN_APPROACH", "LOCAL_ALIGN") or geometry.active is not None
                or observation.get("safety_stop")):
            return
        slots = packet_indices(control)
        if slots != tuple(adapter.operation()["source"]["indices"]) or len(slots) != 2:
            return
        if report.get("grasp_verified") or control._repairing:
            return
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        position, _ = control._snapshot_pose(observation)
        if not np.isfinite(np.r_[pads, position]).all() or max(pads) >= .12:
            return

        if control.total_steps - self.interior_pair_review_step < 4:
            return
        releases = [
            row for row in control.batch_reports
            if all(bool(row.get(field)) for field in (
                "quantity_verified", "grasp_verified", "actual_opening_reached", "bilateral_contact_cleared",
            ))
        ]
        if {row["batch_index"] for row in releases} != set(range(batch)):
            return
        column, start = divmod(slots[0], 20)
        center = grid_group_xy(self.interior_pair_lattice, column + 1, start, 2, SOURCE_SLOT_PITCH_M)
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if (position[2] < rim + .018 or np.linalg.norm(position[:2] - center) > .025
                or np.linalg.norm(control._selected_center[:2] - center) > .006):
            return
        self.interior_pair_review_step = control.total_steps
        scope = FrontGridScope(self.occupancy_reader, self.interior_pair_lattice)
        try:
            presence = self.occupancy_reader.read(observation)
        finally:
            scope.restore()
        if min(presence[list(slots)]) < .98 or max(presence[[slots[0] - 1, slots[-1] + 1]]) > .05:
            return
        if self.interior_pair_reader is None:
            self.interior_pair_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        if min(self.interior_pair_reader.read(observation)[list(slots)]) < .98:
            return

        bridge = getattr(self, "source_view_bridge", None)
        box = front_grid_source_box(geometry)
        if bridge is None or bridge.control is not control or box is None:
            return
        ends = self.interior_pair_lattice.reshape(2, 2)
        axis = ends[1] - ends[0]
        x, y = axis / np.linalg.norm(axis)
        group = {
            "center": np.r_[center, control.geometry.cookie_model_z_m],
            "rotation": np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]]),
        }
        proposal = copy.copy(control)
        proposal._apply_group_geometry(group)
        preinsert = proposal._preinsert.copy()
        preinsert[2] = max(position[2], preinsert[2] + .008)
        scope = getattr(self, "high_preinsert_scope", None)
        clearance = scope.clearance if scope is not None and scope.control is control else 0.
        reached_preinsert = preinsert + [0., 0., clearance]
        planner = bridge.planner or SourceViewPlanner(bridge.vision)
        nodes = [
            dict(name=name, position=target, rotation=proposal._pick_rotation)
            for name, target in (("preinsert", reached_preinsert), ("pick", proposal._pick))
        ]
        fit = certify_source_grasp_path(planner, observation, nodes, box)
        if fit is None:
            return
        control._apply_group_geometry(group)
        control._preinsert = preinsert
        control._initial_opening = control.opening = opening_from_gap(
            SOURCE_SLOT_PITCH_M + 2 * control.half_size[1] + .0015,
        )
        control._advance("ALIGN_RETURN")
        self.interior_pair_staged = True
        self.emit_neural({
            "event": "stage_checked_interior_pair_at_high_preinsert", "batch": batch, "slots": list(slots),
            "preinsert_m": reached_preinsert.tolist(), "minimum_cad_separation_m": fit["minimum_cad_separation_m"],
        })
