"""Keep the final four-cookie placement clear of a released same-lane singleton."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from single_prefill_spacing_policy import SinglePrefillSpacingDiagnostic, make_candidate as make_control


__all__ = ["make_candidate", "make_control"]

CLEARANCE_M = 0.004
WALL_MARGIN_M = 0.002


def final_lane_offset(adapter, inner_half_y, cookie_half_y):
    if adapter.initial_count != 1 or len(adapter.operations) != 3:
        return 0.0
    first, prior, final = adapter.operations
    if (first["count"] != 4 or prior["count"] != 1 or final["count"] != 4
            or first["target_column"] == final["target_column"]
            or prior["target_column"] != final["target_column"]):
        return 0.0
    occupied_row, = prior["target_rows"]
    if occupied_row not in (0, 4) or final["target_rows"] != [
        row for row in range(5) if row != occupied_row
    ]:
        return 0.0
    direction = 1 if occupied_row == 0 else -1
    center_y = float(final["center_local"][1])
    available = inner_half_y - WALL_MARGIN_M - direction * center_y - final["count"] * cookie_half_y
    return direction * CLEARANCE_M if np.isfinite(available) and available >= CLEARANCE_M else 0.0


class FinalLaneClearance:
    def __init__(self, control, offset, emit):
        self.control = control
        self.offset = offset
        self.emit = emit
        self.original = control._place_pose
        self.hook = self.place_pose
        self.activated = False
        control._place_pose = self.hook

    def restore(self):
        if self.control._place_pose is not self.hook:
            raise ValueError("Unexpected final-lane placement wrapper")
        self.control._place_pose = self.original

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        position, rotation = self.original(scene, clearance)
        report = control.current_report or {}
        box = control._target_box_reference or {}
        if (control.batch_index != 2 or control.count != 4 or control._repairing
                or control.stage != "TRANSPORT" or clearance != 0 or not control._place_box_frozen
                or not box.get("anchor_confirmed") or box.get("confidence", 0) < 0.8
                or not report.get("grasp_verified") or not report.get("count_verified")
                or report.get("observed_held_count") != 4):
            return position, rotation
        prior = next((row for row in reversed(control.batch_reports) if row["batch_index"] == 1), {})
        if (prior.get("release_state") != "valid" or not prior.get("bilateral_contact_cleared")
                or not prior.get("actual_opening_reached")):
            return position, rotation
        yaw = float(box["yaw"])
        if not np.isfinite([yaw, float(box["confidence"])]).all():
            return position, rotation
        local = np.array([0.0, self.offset, 0.0])
        world = self.offset * np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        control._expected_local_center = np.asarray(control._expected_local_center) + local
        if not self.activated:
            self.activated = True
            self.emit({
                "event": "clear_final_packet_from_released_singleton",
                "batch": control.batch_index,
                "controller_step": control.total_steps,
                "local_y_shift_m": self.offset,
                "world_shift_m": world.tolist(),
                "prior_release": "valid_and_bilateral_clear",
            })
        return np.asarray(position) + world, rotation


class SinglePrefillFinalClearanceDiagnostic(SinglePrefillSpacingDiagnostic):
    final_lane_clearance = None

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        control = self.inner.controller
        geometry = control.geometry
        inner_half_y = float(geometry.target_bin_half_size_m[1]) - float(geometry.bin_wall_thickness_m)
        offset = final_lane_offset(control.explicit_packet_adapter, inner_half_y, float(control.half_size[1]))
        if offset:
            self.final_lane_clearance = FinalLaneClearance(control, offset, self.emit_neural)

    def restore_final_lane_clearance(self):
        if self.final_lane_clearance is not None:
            self.final_lane_clearance.restore()
            self.final_lane_clearance = None

    def reset(self, context):
        self.restore_final_lane_clearance()
        super().reset(context)

    def close(self):
        self.restore_final_lane_clearance()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SinglePrefillFinalClearanceDiagnostic)
