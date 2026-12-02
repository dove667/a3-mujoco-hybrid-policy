"""Reserve clearance between lanes when moving the first packet inward."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from empty_first_packet_clearance_policy import (
    EDGE_MARGIN_M,
    INWARD_M,
    EmptyFirstPacketClearance,
    EmptyFirstPacketClearanceDiagnostic,
    inward_offset,
    make_candidate as make_control,
)
from multitarget_policy import configured
from vacant_source_endbands_policy import VacantSourceEndBandsDiagnostic


def across_axis(yaw):
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def has_outer_margin(control, shifted_x):
    geometry = control.geometry
    inner_edge = float(geometry.target_bin_half_size_m[0]) - float(geometry.bin_wall_thickness_m)
    gap = inner_edge - abs(shifted_x) - float(control.half_size[0])
    return np.isfinite(gap) and gap >= EDGE_MARGIN_M - 1e-9


def coupled_inward_offset(control):
    offset = inward_offset(control)
    if not offset:
        return 0.0
    first, *rest = control.explicit_packet_adapter.operations
    opposite = [op for op in rest if op["target_column"] != first["target_column"]]
    if not opposite or any(
        np.sign(op["center_local"][0]) != np.sign(offset)
        or not has_outer_margin(control, float(op["center_local"][0]) + offset)
        for op in opposite
    ):
        return 0.0
    return offset


class CoupledLaneClearance(EmptyFirstPacketClearance):
    def __init__(self, control, offset, emit):
        self.first_placement = None
        self.emit_original = emit
        super().__init__(control, offset, self.capture_first)

    def capture_first(self, event):
        control = self.control
        box = control._target_box_reference
        local = np.asarray(control._expected_local_center)
        axis = across_axis(float(box["yaw"]))
        along = np.array([-axis[1], axis[0], 0.0])
        world = np.asarray(box["center"]) + local[0] * axis + local[1] * along
        self.first_placement = (control.current_report["attempt"], world)
        self.emit_original(event)

    def place_pose(self, scene, clearance=0.0):
        position, rotation = super().place_pose(scene, clearance)
        control = self.control
        if (self.first_placement is None or control.batch_index == 0 or control._repairing
                or control.stage != "TRANSPORT" or clearance != 0.0 or not control._place_box_frozen):
            return position, rotation
        adapter = control.explicit_packet_adapter
        current = adapter.operations[control.batch_index]
        first = adapter.operations[0]
        if first["target_column"] == current["target_column"]:
            return position, rotation
        report = control.current_report or {}
        box = control._target_box_reference or {}
        if (not box.get("anchor_confirmed") or not report.get("grasp_verified")
                or not report.get("count_verified") or report.get("observed_held_count") != current["count"]):
            return position, rotation
        first_attempt, first_world = self.first_placement
        released = next((row for row in reversed(control.batch_reports)
                         if row["batch_index"] == 0 and row.get("attempt") == first_attempt), {})
        if (released.get("release_state") != "valid" or not released.get("actual_opening_reached")
                or not released.get("bilateral_contact_cleared")):
            return position, rotation
        confidence = float(box.get("confidence", 0.0))
        yaw = float(box.get("yaw", np.nan))
        local = np.asarray(control._expected_local_center)
        if (not np.isfinite([yaw, confidence]).all() or confidence < 0.8 or local.shape != (3,)
                or not np.isfinite(local).all()
                or abs(local[0] - float(current["center_local"][0])) > 0.0005):
            return position, rotation
        axis = across_axis(yaw)
        previous_x = float((first_world - np.asarray(box["center"])) @ axis)
        shifted_x = float(local[0]) + self.offset
        gap = abs(shifted_x - previous_x) - 2 * float(control.half_size[0])
        if (not np.isfinite(gap) or np.sign(local[0]) != np.sign(self.offset)
                or np.sign(previous_x) == np.sign(shifted_x)
                or gap < EDGE_MARGIN_M - 1e-9 or not has_outer_margin(control, shifted_x)):
            return position, rotation
        world_shift = self.offset * axis
        control._expected_local_center = local + [self.offset, 0.0, 0.0]
        self.emit_original({
            "event": "preserve_gap_from_inward_first_packet",
            "batch": control.batch_index, "controller_step": control.total_steps,
            "local_x_shift_m": self.offset, "world_shift_m": world_shift.tolist(),
            "nominal_cross_lane_gap_m": gap, "box_measurement_id": box.get("measurement_id"),
        })
        return np.asarray(position) + world_shift, rotation


class CoupledLaneClearanceDiagnostic(EmptyFirstPacketClearanceDiagnostic):
    def start(self, observation):
        VacantSourceEndBandsDiagnostic.start(self, observation)
        if not self.variable_branch:
            return
        control = self.inner.controller
        offset = coupled_inward_offset(control)
        if offset:
            self.clearance_hook = CoupledLaneClearance(control, offset, self.emit_neural)


def make_candidate():
    install_base_geometry_hook()
    return configured(CoupledLaneClearanceDiagnostic)
