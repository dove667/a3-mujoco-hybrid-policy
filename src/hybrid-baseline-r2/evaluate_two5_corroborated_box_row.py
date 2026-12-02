"""Test a bounded 2×5 placement shift when front RGB conflicts with a weak wrist anchor."""

import numpy as np
from evaluate_two5_refresh_source_gap import RefreshSourceGap, RefreshSourceGapHybrid
from v10_leaves_17e0363838a9.two5_inner.observation_path import PublicPathIK


class CorroboratedBoxRow(RefreshSourceGap):
    def __init__(self, context, front_row):
        super().__init__(context)
        self.front_row = front_row
        self.placement_ik = None
        self.row_correction = None
        self.original_place_pose = self.controller._place_pose
        self.controller._place_pose = self.place_pose

    def place_pose(self, scene, clearance=0.0):
        target, rotation = self.original_place_pose(scene, clearance)
        controller = self.controller
        box = controller._target_box_reference or {}
        initial_y = self.front_row()
        if (
            clearance or controller.stage != "TRANSPORT" or not controller._place_box_frozen
            or controller._repairing or controller._placement_goal is not None
            or initial_y is None or box.get("pose_camera") != "left_wrist"
            or not box.get("anchor_confirmed") or controller._held_pose_confidence < 0.6
        ):
            return target, rotation

        views = box.get("pose_diagnostics") or {}
        wrist = views.get("left_wrist") or {}
        front = views.get("front") or {}
        if (
            wrist.get("metric_observable") is not False or not front.get("metric_observable")
            or not front.get("valid") or not front.get("complete")
            or float(front.get("visible_rim_fraction") or 0) < 0.85 or front.get("center") is None
            or not 0 < float(front.get("uncertainty_m") or 0) <= 0.005
        ):
            return target, rotation

        pitch = float(np.min(np.diff(np.unique(controller.slots[:, 1]))))
        front_y = float(front["center"][1])
        box_y = float(box["center"][1])
        row = np.array([-np.sin(box["yaw"]), np.cos(box["yaw"]), 0.0])
        if (
            row[1] <= 0.95 or abs(initial_y - front_y) > pitch
            or abs(initial_y - box_y) < pitch or (front_y - box_y) * (initial_y - box_y) <= 0
        ):
            return target, rotation

        delta = ((initial_y + front_y) / 2 - box_y) / row[1]
        correction = float(np.clip(delta, -pitch, pitch))
        landing = target + correction * row
        observation = controller._obs
        wrist_position, wrist_rotation = controller._snapshot_pose(observation)
        waypoints = [
            {"name": "current", "position": wrist_position, "rotation": wrist_rotation},
            {"name": "row_landing", "position": landing, "rotation": rotation},
        ]
        if self.placement_ik is None:
            vision = self.policy.active.vision
            self.placement_ik = PublicPathIK(vision.robot_model, vision.config)
        ik = self.placement_ik.check_ik_path(
            observation, waypoints, position_tolerance_m=0.0025, rotation_tolerance_rad=0.07,
        )
        if ik["state"] != "reachable":
            self.log("corroborated_box_row_ik_declined", correction_mm=1000 * correction)
            return target, rotation

        self.log("corroborated_box_row_corrected", correction_mm=1000 * correction,
                 initial_front_y_mm=1000 * initial_y, metric_front_y_mm=1000 * front_y,
                 wrist_y_mm=1000 * box_y)
        reset_delta = np.clip((initial_y - box_y) / row[1], -1.5 * pitch, 1.5 * pitch)
        self.row_correction = (controller.batch_index, (reset_delta - correction) * row)
        return landing, rotation


class CorroboratedBoxRowHybrid(RefreshSourceGapHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, RefreshSourceGap):
            self.close()
            self.controller = CorroboratedBoxRow(context, lambda: self.initial_y)
            self.policy = self.controller
