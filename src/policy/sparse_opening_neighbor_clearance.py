"""Give later adjacent source packets room during five-piece grasps."""

import json

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from sparse_descend_escape_limited_policy import escape_decision
from sparse_residual_inventory import SparseInitialLongitudinal
from sparse_singleton_descent import install_pick_pose
from variable_neural_geometry import packet_indices


def adjacent_packet_offsets(helper):
    control = helper.control
    adapter = control.explicit_packet_adapter
    if adapter.initial_count or len(control.slots) != 20 or len(adapter.operations) < 3:
        return {}
    ends = np.asarray(helper.endpoints, dtype=float).reshape(2, 2)
    across = ends[1] - ends[0]
    width = float(np.linalg.norm(across))
    if not np.isfinite(width) or width <= 0.:
        return {}
    away = np.array([across[1], -across[0], 0.]) * (.0025 / width)
    offsets = {}
    for batch, operation in enumerate(adapter.operations[:-2]):
        packet = tuple(operation["source"]["indices"])
        if len(packet) != 5 or packet[0] % 20 < 2 or max(helper.presence[packet[0] - 2:packet[0]]) > .05:
            continue
        for later in adapter.operations[batch + 2:]:
            neighbor = tuple(later["source"]["indices"])
            if (
                1 <= len(neighbor) <= 3 and neighbor[0] == packet[-1] + 1
                and neighbor[0] // 20 == packet[0] // 20
                and operation["target_column"] == later["target_column"]
                and min(helper.presence[list(packet + neighbor)]) >= .95
            ):
                offsets[batch] = packet, neighbor, away
                break
    return offsets


class SparseOpeningNeighborClearance(SparseInitialLongitudinal):
    neighbor_servo = None
    neighbor_alignment_request = None

    def start(self, observation):
        self.preserved_neighbors = set()
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None:
            return
        offsets = adjacent_packet_offsets(helper)
        if offsets:
            self.install_neighbor_clearance(helper.control, offsets)
            if any(len(neighbor) == 3 for _, neighbor, _ in offsets.values()):
                self.install_protected_neighbor_probe(helper)

    def install_neighbor_clearance(self, control, offsets):
        native = control._servo
        considered = set()
        approach = None

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal approach
            batch = control.batch_index
            choice = offsets.get(batch)
            if choice is None or control.stage != "DESCEND" or packet_indices(control) != choice[0]:
                approach = None
                return native(observation, target, rotation, speed, tolerance)
            packet, neighbor, offset = choice
            pads = np.asarray(observation["observation.force"])[12:14]
            clear = (
                pads.shape == (2,) and np.isfinite(pads).all()
                and max(pads) < .12 and not observation.get("safety_stop")
            )
            if batch not in considered:
                considered.add(batch)
                position, orientation = control._snapshot_pose(observation)
                geometry = control.geometry
                rim = geometry.source_floor_z_m + geometry.source_bin_wall_height_m
                if clear and np.isfinite(position).all() and position[2] >= rim + .008:
                    approach = position + offset, orientation.copy(), control.total_steps
            if approach is None:
                return native(observation, target, rotation, speed, tolerance)
            waypoint, orientation, step = approach
            if not clear or control.total_steps - step > 16:
                approach = None
                return native(observation, target, rotation, speed, tolerance)

            action, reached = native(observation, waypoint, orientation, min(speed, .002), .0004)
            if reached:
                approach = None
                install_pick_pose(control, control._pick + offset, control._pick_rotation)
                control._waypoint_reached()
                self.preserved_neighbors.add(neighbor)
                self.emit_neural({
                    "event": "clear_adjacent_sparse_source_packet", "batch": batch,
                    "slots": list(packet), "neighbor_slots": list(neighbor), "world_shift_m": offset.tolist(),
                    "staging_steps": control.total_steps - step,
                })
            return action, False

        control._servo = servo
        self.neighbor_servo = control, native, servo

    def install_protected_neighbor_probe(self, helper):
        control = helper.control
        native = control._request_alignment_observation
        used = set()
        logged = set()

        def request(observation, scene):
            packet = packet_indices(control)
            if (
                packet not in self.preserved_neighbors or len(packet) != 3 or packet in used
                or control.current_report is None or control.remaining_steps < 300
                or control._alignment_attempt_views < 2 or control._source_recovery_count < 3
                or helper.active is not None or observation.get("safety_stop")
            ):
                return native(observation, scene)
            group = control._group(scene) or {}
            center = np.asarray(group.get("center"), dtype=float)
            observed = group.get("indices")
            observed = () if observed is None else tuple(int(slot) for slot in observed)
            column, start = divmod(packet[0], 20)
            expected = grid_group_xy(helper.endpoints, column + 1, start, 3, .0088333333333333)
            distance = (
                float(np.linalg.norm(center[:2] - expected))
                if center.shape == (3,) and np.isfinite(center).all() else None
            )
            pads = np.asarray(observation["observation.force"])[12:14]
            if packet not in logged:
                logged.add(packet)
                review = {
                    "event": "review_protected_sparse_neighbor", "batch": control.batch_index,
                    "slots": list(packet), "observed_indices": list(observed), "distance_m": distance,
                    "group_confidence": float(group.get("confidence") or 0.),
                }
                print("SPARSE_NEIGHBOR_REVIEW " + json.dumps(review), flush=True)
                self.emit_neural(review)
            if (
                packet != observed or distance is None or distance > .005
                or pads.shape != (2,) or not np.isfinite(pads).all()
                or (group.get("tilt_verified") and float(group.get("tilt_deg") or 0.) > 10.)
            ):
                return native(observation, scene)
            decision = escape_decision(control, scene, pads, helper.presence)
            if decision is None:
                return native(observation, scene)
            used.add(packet)
            control.current_report.update(
                alignment_verified=False, alignment_mode="public_confirmed_force_guided_probe",
                escape_group_confidence=decision["group_confidence"],
            )
            self.emit_neural({
                "event": "probe_protected_sparse_neighbor", "batch": control.batch_index,
                "distance_m": distance, **decision,
            })
            control._advance("DESCEND")

        control._request_alignment_observation = request
        self.neighbor_alignment_request = control, native, request

    def restore_neighbor_alignment_request(self):
        if self.neighbor_alignment_request is not None:
            control, native, request = self.neighbor_alignment_request
            if control._request_alignment_observation is not request:
                raise RuntimeError("Another component replaced sparse neighbor alignment")
            control._request_alignment_observation = native
            self.neighbor_alignment_request = None

    def restore_neighbor_clearance(self):
        if self.neighbor_servo is not None:
            control, native, servo = self.neighbor_servo
            if control._servo is not servo:
                raise RuntimeError("Another component replaced sparse neighbor clearance")
            control._servo = native
            self.neighbor_servo = None

    def reset(self, context):
        self.restore_neighbor_alignment_request()
        self.restore_neighbor_clearance()
        super().reset(context)

    def close(self):
        self.restore_neighbor_alignment_request()
        self.restore_neighbor_clearance()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseOpeningNeighborClearance)
