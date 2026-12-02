"""Add a small inward margin to a verified first placement in an empty large box."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control
from variable_packet_controller import nominal_target_grid


MAXIMUM_INWARD_SHIFT_M = .002
MINIMUM_OPPOSITE_LANE_GAP_M = .002


class FirstReleaseWallClearance:
    def __init__(self, control, emit):
        self.control = control
        self.emit = emit
        self.adapter = control.explicit_packet_adapter
        self.original = control._place_pose
        lane_x = nominal_target_grid(control)[:, 0, 0]
        separation = lane_x[1] - lane_x[0]
        available = abs(separation) - 2 * control.half_size[0] - MINIMUM_OPPOSITE_LANE_GAP_M
        self.shift_m = min(MAXIMUM_INWARD_SHIFT_M, max(0., available))
        self.applied = set()
        control._place_pose = self.place_pose

    def place_pose(self, scene, clearance=0.0):
        position, rotation = self.original(scene, clearance)
        control = self.control
        report = control.current_report or {}
        reference = control._target_box_reference or {}
        if (clearance != 0.0 or control.stage not in ("TRANSPORT", "PLACE")
                or not control._place_box_frozen or control.batch_index != 0
                or control._repairing or control.count != 5 or self.shift_m <= 0
                or report.get("grasp_verified") is not True or report.get("observed_held_count") != 5
                or not reference.get("anchor_confirmed")):
            return position, rotation

        lane = self.adapter.operation()["target_column"]
        local_offset = self.shift_m if lane == 0 else -self.shift_m
        yaw = float(reference.get("yaw", 0.))
        delta = local_offset * np.array([np.cos(yaw), np.sin(yaw), 0.])
        control._expected_local_center = np.asarray(control._expected_local_center) + [local_offset, 0., 0.]
        attempt = report["attempt"]
        if attempt not in self.applied:
            self.applied.add(attempt)
            self.emit({
                "event": "apply_first_release_wall_clearance",
                "batch": control.batch_index, "attempt": attempt,
                "local_x_shift_m": local_offset, "world_offset_m": delta.tolist(),
            })
        return position + delta, rotation

    def restore(self):
        self.control._place_pose = self.original


class FirstReleaseWallDiagnostic(RegisteredPostureDiagnostic):
    first_release_wall_clearance = None

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        control = self.inner.controller
        refined = next(row["refined"] for row in self.events if row.get("event") == "initial_public_target_scene")
        adapter = control.explicit_packet_adapter
        if len(control.slots) == 20 and refined["instance_count"] == 1 and not adapter.initial_count:
            self.first_release_wall_clearance = FirstReleaseWallClearance(control, self.emit_neural)
            self.emit_neural({
                "event": "declare_first_release_wall_clearance",
                "maximum_inward_shift_m": self.first_release_wall_clearance.shift_m,
            })

    def restore_first_release_wall_clearance(self):
        if self.first_release_wall_clearance is not None:
            self.first_release_wall_clearance.restore()
            self.first_release_wall_clearance = None

    def reset(self, context):
        self.restore_first_release_wall_clearance()
        super().reset(context)

    def close(self):
        self.restore_first_release_wall_clearance()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(FirstReleaseWallDiagnostic)
