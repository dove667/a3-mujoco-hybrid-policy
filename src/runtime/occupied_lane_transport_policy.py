"""Raise verified payloads crossing a previously filled large-box lane."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic
from stable90_policy import make_candidate as make_control

__all__ = ["make_control", "make_margin12", "make_margin20"]


class OccupiedLaneTransport:
    def __init__(self, control, margin_m, emit):
        self.control = control
        self.original_pose = control._place_pose
        self.adapter = control.explicit_packet_adapter
        self.margin_m = margin_m
        self.emit = emit
        self.attempt_heights = {}
        control._place_pose = self.place_pose

    def restore(self):
        self.control._place_pose = self.original_pose

    def transport_margin(self, operation):
        control = self.control
        occupied_lanes = {
            self.adapter.operations[row["batch_index"]]["target_column"]
            for row in control.batch_reports
            if row["batch_index"] < control.batch_index
            and row.get("grasp_verified") is True
            and row.get("release_state") == "valid"
        }
        destination_lane = operation["target_column"]
        if 1 - destination_lane not in occupied_lanes:
            return 0.0

        box = control._target_box_reference
        if not box or not box.get("anchor_confirmed") or control._obs is None:
            return None
        position, rotation = control._snapshot_pose(control._obs)
        offset = control._held_center_local
        if offset is None:
            offset = control._group_offset
        yaw = float(box.get("yaw", 0.0))
        across = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        payload_local_x = float(across @ (position + rotation @ offset - np.asarray(box["center"])))
        destination_x = float(operation["center_local"][0])
        if not np.isfinite(payload_local_x) or payload_local_x * destination_x >= 0:
            return 0.0
        self.emit({
            "event": "raise_transport_across_occupied_target_lane",
            "batch": control.batch_index,
            "attempt": control.current_report["attempt"],
            "transport_margin_m": self.margin_m,
            "prior_released_lanes": sorted(occupied_lanes),
            "payload_target_local_x_m": payload_local_x,
            "destination_target_local_x_m": destination_x,
        })
        return self.margin_m

    def place_pose(self, scene, clearance=0.0):
        position, rotation = self.original_pose(scene, clearance)
        control = self.control
        report = control.current_report or {}
        if (control.stage != "TRANSPORT" or clearance <= 0 or control._repairing
                or control.count != 5 or report.get("grasp_verified") is not True
                or report.get("observed_held_count") != 5):
            return position, rotation
        key = (control.batch_index, report["attempt"])
        if key not in self.attempt_heights:
            margin = self.transport_margin(self.adapter.operation())
            if margin is not None:
                self.attempt_heights[key] = margin
        height = self.attempt_heights.get(key, 0.0)
        if height:
            position = position + np.array([0.0, 0.0, height])
        return position, rotation


class OccupiedLaneTransportDiagnostic(Stable90Diagnostic):
    margin_m = .012

    def start(self, observation):
        super().start(observation)
        if self.variable_branch and self.events[0]["capacity"] == 20:
            control = self.inner.controller
            adapter = control.explicit_packet_adapter
            if adapter.initial_count == 0:
                self.occupied_lane_transport = OccupiedLaneTransport(
                    control, self.margin_m, self.emit_neural)

    def restore_occupied_lane_transport(self):
        helper = getattr(self, "occupied_lane_transport", None)
        if helper is not None:
            helper.restore()
            self.occupied_lane_transport = None

    def reset(self, context):
        self.restore_occupied_lane_transport()
        super().reset(context)

    def close(self):
        self.restore_occupied_lane_transport()
        super().close()


class OccupiedLaneTransport20(OccupiedLaneTransportDiagnostic):
    margin_m = .020


def make_margin12():
    install_base_geometry_hook()
    return configured(OccupiedLaneTransportDiagnostic)


def make_margin20():
    install_base_geometry_hook()
    return configured(OccupiedLaneTransport20)
