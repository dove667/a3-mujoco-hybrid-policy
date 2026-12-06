"""Reserve descent clearance on the first column of an initially empty large box."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from integrated_development_policy import IntegratedMissingColumnPolicy
from multitarget_policy import configured
from public_controller_readout import policy_controller
from small_box_wall_clearance import payload_projection
from target_yaw_trial import TargetYawTrial


MAX_INSET_M = .0025
MIN_INSET_M = .0005
MIN_COLUMN_GAP_M = .0015
INSET_STEPS = 3


class LargeBoxWallClearance(IntegratedMissingColumnPolicy):
    """Move two verified five-cookie packets toward the center before descent."""

    native_large_wall_servo = None
    wall_control = None
    wall_batch = None
    wall_action = None
    wall_steps = 0

    def act(self, observation, task=""):
        if self.missing_source_column:
            control = policy_controller(self)
            if self.native_large_wall_servo is not None and (
                control is not self.wall_control or control.stage != "PLACE"
                or control.batch_index != self.wall_batch
            ):
                self.restore_large_wall_servo()
            if (control is not None and control.stage == "PLACE"
                    and control.batch_index in (0, 1) and control.batch_index != self.wall_batch):
                self.wall_batch = control.batch_index
                self.review_wall_clearance(control, observation)
        return super().act(observation, task)

    def review_wall_clearance(self, control, observation):
        adapter = getattr(control, "explicit_packet_adapter", None)
        operations = adapter.operations if adapter is not None else ()
        if (len(operations) != 4 or adapter.initial_count or control._repairing
                or [op["count"] for op in operations] != [5, 5, 5, 5]
                or [op["target_column"] for op in operations] != [0, 0, 1, 1]
                or control._placement_goal is None):
            return
        self.review_projected_wall_clearance(
            control, observation, float(operations[2]["center_local"][0]),
            "review_large_box_first_column_wall",
        )

    def review_projected_wall_clearance(self, control, observation, opposite_x, event):
        box = control._target_box_reference or {}
        report = control.current_report or {}
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        if (not box.get("visible") or box.get("occluded") or float(box.get("confidence") or 0) < .65
                or not bool(report.get("grasp_verified")) or not bool(report.get("count_verified"))
                or pads.shape != (2,) or not np.isfinite(pads).all()
                or min(pads) < .20 or max(pads) > 3.):
            return
        position, rotation = control._placement_goal
        projection_report = {
            "planning_held_center_tool": report.get("planning_held_center_tool", report.get("held_center_tool")),
            "planning_held_rotation_tool": report.get("planning_held_rotation_tool", report.get("held_rotation_tool")),
        }
        width = control._held_width
        if width is None or not np.isfinite(width) or width <= 0.:
            return
        projected = payload_projection(projection_report, position, rotation, box, control.half_size, width)
        box_error = float(box.get("position_error_m") or 0.)
        expected = np.asarray(control._expected_local_center, dtype=float)
        if projected is None or not np.isfinite(box_error) or expected.shape != (3,) or not np.isfinite(expected).all():
            return
        axis, center_x, half_extent = projected
        if center_x >= -.015:
            return
        inner_half = float(control.geometry.target_bin_half_size_m[0] - control.geometry.bin_wall_thickness_m)
        wall_margin = inner_half + center_x - half_extent
        column_gap = opposite_x - center_x - half_extent - float(control.half_size[0])
        inset = min(MAX_INSET_M, box_error - wall_margin, column_gap - MIN_COLUMN_GAP_M)
        self.emit_neural({
            "event": event,
            "batch": control.batch_index, "wall_margin_m": wall_margin, "column_gap_m": column_gap,
            "box_position_error_m": box_error, "inset_m": inset if inset >= MIN_INSET_M else 0.,
        })
        if inset < MIN_INSET_M:
            return
        offset = axis * inset
        control._placement_goal = (np.asarray(position) + offset, np.asarray(rotation).copy())
        control._expected_local_center = expected + [inset, 0., 0.]
        report["placement_goal_position"] = control._placement_goal[0].tolist()
        self.wall_action = offset / (control.translation_scale * INSET_STEPS)
        self.wall_steps = INSET_STEPS
        self.wall_control, self.native_large_wall_servo = control, control._servo
        control._servo = self.place_after_inset

    def place_after_inset(self, observation, target, rotation, speed=.004, tolerance=.0025):
        if self.wall_steps and self.wall_control.stage == "PLACE":
            action = self.wall_control._hold()
            action[:3] = self.wall_action
            self.wall_steps -= 1
            return action, False
        return self.native_large_wall_servo(observation, target, rotation, speed, tolerance)

    def restore_large_wall_servo(self):
        if self.native_large_wall_servo is not None:
            self.wall_control._servo = self.native_large_wall_servo
        self.wall_control, self.native_large_wall_servo = None, None
        self.wall_action, self.wall_steps = None, 0

    def reset(self, context):
        self.restore_large_wall_servo()
        self.wall_batch = None
        super().reset(context)

    def close(self):
        self.restore_large_wall_servo()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(LargeBoxWallClearance)


class InitialTargetYawClearance(LargeBoxWallClearance):
    """Use the base initial-yaw decision with the same wall-clearance policy."""

    def allow_initial_yaw(self, control):
        return TargetYawTrial.allow_initial_yaw(self, control)


def make_initial_yaw_candidate():
    install_base_geometry_hook()
    return configured(InitialTargetYawClearance)
