"""Move a confirmed first four-cookie placement away from the outer wall."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from vacant_source_endbands_policy import VacantSourceEndBandsDiagnostic
from vacant_source_endbands_policy import make_candidate as make_control


INWARD_M = 0.002
EDGE_MARGIN_M = 0.002


def inward_offset(control):
    adapter = control.explicit_packet_adapter
    if len(control.slots) != 10 or adapter.initial_count != 0 or not adapter.operations:
        return 0.0
    first = adapter.operations[0]
    if first["count"] != 4 or first["target_index"] != 0:
        return 0.0
    lane = float(first["center_local"][0])
    if not 0.015 <= abs(lane) <= 0.040:
        return 0.0
    geometry = control.geometry
    half_cookie = float(control.half_size[0])
    inner_edge = float(geometry.target_bin_half_size_m[0]) - float(geometry.bin_wall_thickness_m)
    shifted_lane = abs(lane) - INWARD_M
    wall_gap = inner_edge - shifted_lane - half_cookie
    opposite_gap = abs(lane) + shifted_lane - 2 * half_cookie
    if not np.isfinite([wall_gap, opposite_gap]).all() or min(wall_gap, opposite_gap) < EDGE_MARGIN_M:
        return 0.0
    return float(-np.copysign(INWARD_M, lane))


class EmptyFirstPacketClearance:
    def __init__(self, control, offset, emit):
        self.control = control
        self.offset = offset
        self.emit = emit
        self.original = control._place_pose
        self.hook = self.place_pose
        control._place_pose = self.hook

    def restore(self):
        if self.control._place_pose is not self.hook:
            raise ValueError("Unexpected first-packet placement wrapper")
        self.control._place_pose = self.original

    def place_pose(self, scene, clearance=0.0):
        position, rotation = self.original(scene, clearance)
        control = self.control
        report = control.current_report or {}
        box = control._target_box_reference or {}
        if (control.batch_index != 0 or control.count != 4 or control._repairing or control.completed_indices
                or control.stage != "TRANSPORT" or clearance != 0.0 or not control._place_box_frozen
                or not box.get("anchor_confirmed") or not report.get("grasp_verified")
                or not report.get("count_verified") or report.get("observed_held_count") != 4):
            return position, rotation
        yaw = float(box.get("yaw", np.nan))
        confidence = float(box.get("confidence", 0))
        local = np.asarray(control._expected_local_center)
        planned_x = float(control.explicit_packet_adapter.operations[0]["center_local"][0])
        if (not np.isfinite([yaw, confidence]).all() or confidence < 0.8 or local.shape != (3,)
                or not np.isfinite(local).all() or abs(local[0] - planned_x) > 0.0005):
            return position, rotation
        world = self.offset * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        control._expected_local_center = local + [self.offset, 0.0, 0.0]
        self.emit({
            "event": "clear_empty_box_first_packet_from_outer_wall",
            "batch": control.batch_index,
            "controller_step": control.total_steps,
            "local_x_shift_m": self.offset,
            "world_shift_m": world.tolist(),
            "box_measurement_id": box.get("measurement_id"),
        })
        return np.asarray(position) + world, rotation


class EmptyFirstPacketClearanceDiagnostic(VacantSourceEndBandsDiagnostic):
    clearance_hook = None

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        control = self.inner.controller
        offset = inward_offset(control)
        if offset:
            self.clearance_hook = EmptyFirstPacketClearance(control, offset, self.emit_neural)

    def restore_clearance_hook(self):
        if self.clearance_hook is not None:
            self.clearance_hook.restore()
            self.clearance_hook = None

    def reset(self, context):
        self.restore_clearance_hook()
        super().reset(context)

    def close(self):
        self.restore_clearance_hook()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(EmptyFirstPacketClearanceDiagnostic)
