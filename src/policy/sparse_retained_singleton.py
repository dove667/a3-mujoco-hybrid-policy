"""Reassociate an isolated late singleton using the retained public lattice."""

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


class SparseRetainedSingleton:
    singleton_source_hook = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        bridge = getattr(self, "source_view_bridge", None)
        if geometry is None or bridge is None or bridge.control is not geometry.control:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        operations = adapter.operations
        planned = [slot for packet in operations for slot in packet["source"]["indices"]]
        if (len(control.slots) != 20 or adapter.initial_count or len(planned) != 20
                or set(planned) != set(np.flatnonzero(geometry.presence >= .95))):
            return
        for batch, (prior, current) in enumerate(zip(operations, operations[1:]), 1):
            first = prior["source"]
            second = current["source"]
            if (prior["count"] == 5 and current["count"] == 1
                    and first["column"] == second["column"] and first["indices"][-1] + 1 == second["indices"][0]):
                self.install_retained_singleton(bridge, geometry, batch, second["indices"][0])
                break

    def install_retained_singleton(self, bridge, geometry, batch, slot):
        control = geometry.control
        endpoints = geometry.endpoints.copy()
        expected = grid_group_xy(endpoints, slot // 20 + 1, slot % 20, 1, SOURCE_SLOT_PITCH_M)
        native = bridge.supply
        reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        measured = []
        last_sample = -10
        used = False

        def supply(observation, scene):
            nonlocal last_sample, used
            step = control.total_steps
            if (used or control.batch_index != batch or control.stage not in ("SELECT", "SOURCE_OBSERVE")
                    or packet_indices(control) != (slot,) or observation.get("safety_stop")
                    or step - last_sample < 6 or geometry.active is not None):
                return native(observation, scene)

            pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
            wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
            rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
            if (not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12
                    or wrist[2] < rim + .010 or np.linalg.norm(wrist[:2] - expected) > .050
                    or (scene.get("held") or {}).get("currently_held") is True
                    or not any(row.get("batch_index") == batch - 1 and row.get("count_verified") is True
                               and row.get("release_state") == "valid" for row in control.batch_reports)):
                return native(observation, scene)
            existing = scene.get("group") or {}
            if existing.get("tilt_verified") and float(existing.get("tilt_deg") or 0.) > 10.:
                return native(observation, scene)

            last_sample = step
            scope = FrontGridScope(self.occupancy_reader, endpoints)
            try:
                presence = self.occupancy_reader.read(observation)
            finally:
                scope.restore()
            neighbors = [i for i in (slot - 1, slot + 1) if i // 20 == slot // 20]
            if (presence[slot] < .95 or any(presence[i] > .10 for i in neighbors)
                    or reader.read(observation)[slot] < .97):
                return native(observation, scene)
            measured.append(step)
            del measured[:-2]
            if (len(measured) < 2 or step - measured[0] > 100 or control.stage != "SELECT"
                    or control._source_view_active_packet is not None):
                return native(observation, scene)

            box = front_grid_source_box(geometry)
            if box is None:
                return native(observation, scene)
            ends = endpoints.reshape(2, 2)
            axis = ends[1] - ends[0]
            x, y = axis / np.linalg.norm(axis)
            group = {
                "center": np.r_[expected, control.geometry.cookie_model_z_m],
                "rotation": np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]]),
                "indices": [slot], "confidence": float(presence[slot]), "tilt_verified": False,
                "geometry_source": "retained public source grid and repeated upright views",
                "measurement_step": step, "measurement_id": f"retained_singleton:{slot}:{step}",
            }
            proposal = copy.copy(control)
            proposal._apply_group_geometry(group)
            planner = bridge.planner or SourceViewPlanner(bridge.vision)
            nodes = [dict(name=name, position=pos, rotation=proposal._pick_rotation)
                     for name, pos in (("approach", proposal._high), ("preinsert", proposal._preinsert),
                                       ("pick", proposal._pick))]
            fit = certify_source_grasp_path(planner, observation, nodes, box)
            if fit is None:
                return native(observation, scene)

            used = True
            control._e_source_view_required = False
            control._source_reassociation_pending = None
            self.emit_neural({
                "event": "reassociate_retained_sparse_singleton", "batch": batch, "slot": slot,
                "public_views": measured.copy(), "center_m": group["center"].tolist(),
                "minimum_cad_separation_m": fit["minimum_cad_separation_m"],
            })
            return {**scene, "group": group}

        bridge.supply = supply
        self.singleton_source_hook = bridge, native, supply

    def restore_retained_singleton(self):
        if self.singleton_source_hook is not None:
            bridge, native, supply = self.singleton_source_hook
            if bridge.supply is supply:
                bridge.supply = native
            self.singleton_source_hook = None

    def reset(self, context):
        self.restore_retained_singleton()
        super().reset(context)

    def close(self):
        self.restore_retained_singleton()
        super().close()
