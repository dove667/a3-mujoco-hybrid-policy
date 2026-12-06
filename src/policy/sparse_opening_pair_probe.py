"""Allow one native insertion probe for a supported opening pair in a sparse large box."""

import json
import os

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from sparse_descend_escape_limited_policy import escape_decision
from sparse_first_lane_order import SparseFirstLaneOrder
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


def supported_opening_pair(geometry, operations):
    current = tuple(operations[0]["source"]["indices"])
    slots = [slot for packet in operations for slot in packet["source"]["indices"]]
    if (
        len(current) != 2 or len(slots) != 20 or len(set(slots)) != len(slots)
        or set(slots) != set(np.flatnonzero(geometry.presence >= .95))
        or np.min(geometry.presence[list(current)]) < .99
        or np.min(geometry.upright[list(current)]) < .99
    ):
        return None
    return current


class SparseOpeningPairProbe(SparseFirstLaneOrder):
    opening_probe_request = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        operations = adapter.operations
        if (len(control.slots) != 20 or adapter.initial_count or not operations
                or len(operations[0]["source"]["indices"]) != 2):
            return
        reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        slots = supported_opening_pair(geometry, operations)
        if slots is None:
            return
        supported_initially = min(reader.read(observation)[list(slots)]) >= .65

        native = control._request_alignment_observation
        column, start = divmod(slots[0], 20)
        expected = grid_group_xy(geometry.endpoints, column + 1, start, 2, .0088333333333333)
        used = inspected = False
        near_views = []

        def request(obs, scene):
            nonlocal used, inspected
            if (
                used or control.batch_index != 0 or packet_indices(control) != slots
                or control.current_report is None or control.remaining_steps < 300
                or obs.get("safety_stop") or geometry.active is not None
            ):
                return native(obs, scene)
            group = control._group(scene) or {}
            pads = np.asarray(control._touch(obs), dtype=float)
            center = np.asarray(group.get("center"), dtype=float)
            close_to_expected = (
                center.shape == (3,) and np.isfinite(center).all()
                and np.linalg.norm(center[:2] - expected) <= .006
            )
            decision = None
            if close_to_expected and np.isfinite(pads).all() and not (
                group.get("tilt_verified") and float(group.get("tilt_deg") or 0.) > 10.
            ):
                if not supported_initially:
                    self.observe_opening_pair_posture(reader, controller=control, observation=obs,
                                                      group=group, slots=slots, expected=expected, views=near_views)
                if supported_initially or len(near_views) == 2:
                    decision = escape_decision(control, scene, pads, geometry.presence)
            if not inspected and control._source_recovery_count >= 3:
                inspected = True
                print("SPARSE_OPENING_PAIR_REVIEW " + json.dumps({
                    "slots": list(slots), "near_center_supported": bool(close_to_expected),
                    "near_confidence": float(group.get("confidence") or 0.),
                    "near_views": int(control._alignment_attempt_views), "probe_admitted": decision is not None,
                }), flush=True)
            if decision is None:
                return native(obs, scene)

            used = True
            control.current_report.update(
                alignment_verified=False, alignment_mode="public_confirmed_force_guided_probe",
                escape_group_confidence=decision["group_confidence"],
                escape_public_presence=decision["public_presence"],
                escape_recovery_count=decision["recovery_count"],
            )
            self.emit_neural({
                "event": "probe_supported_sparse_opening_pair",
                "batch": 0, "slots": list(slots), "group_confidence": decision["group_confidence"],
                "failed_recoveries": decision["recovery_count"],
                "near_upright_views": [step for step, _ in near_views],
            })
            control._advance("DESCEND")

        control._request_alignment_observation = request
        self.opening_probe_request = control, native

    @staticmethod
    def observe_opening_pair_posture(reader, *, controller, observation, group, slots, expected, views):
        step = controller.total_steps
        if views and step - views[-1][0] > 120:
            views.clear()
        if views and step - views[-1][0] < 6:
            return
        measurement = group.get("measurement_id")
        eef = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        rim = controller.geometry.source_floor_z_m + controller.geometry.source_bin_wall_height_m
        if (
            not measurement or group.get("measurement_step") not in (step, step + 1)
            or tuple(group.get("indices") or ()) != slots
            or not np.isfinite(eef).all() or eef[2] < rim + .008
            or np.linalg.norm(eef[:2] - expected) > .019
            or max(controller._touch(observation)) >= .12
        ):
            return
        if min(reader.read(observation)[list(slots)]) >= .95:
            views.append((step, measurement))
            del views[:-2]

    def restore_opening_probe(self):
        if self.opening_probe_request is not None:
            control, native = self.opening_probe_request
            control._request_alignment_observation = native
            self.opening_probe_request = None

    def reset(self, context):
        self.restore_opening_probe()
        super().reset(context)

    def close(self):
        self.restore_opening_probe()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseOpeningPairProbe)
