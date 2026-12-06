"""Finish a stalled three-piece descent from an observed near-nominal pose."""

import numpy as np

from deferred_source_trial import SOURCE_SLOT_PITCH_M
from source_x_bound import grid_group_xy
from sparse_singleton_descent import install_pick_pose
from variable_neural_geometry import packet_indices
from controllers.two5_source1.geometry.rule_controller import PAD_OFFSET, gap_from_opening


class SparseThreeGrasp:
    source_three_endpoints = None

    def reset(self, context):
        self.source_three_endpoints = None
        self.certified_triple_attempt = None
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is not None and len(geometry.control.slots) == 10:
            self.source_three_endpoints = geometry.endpoints.copy()

    def act(self, observation, task=""):
        if self.source_three_endpoints is not None and self.certified_triple_attempt is None:
            self.review_sparse_three_descent(observation)
        return super().act(observation, task)

    def review_sparse_three_descent(self, observation):
        geometry = self.variable_geometry_helper
        control = geometry.control
        adapter = control.explicit_packet_adapter
        report = control.current_report or {}
        if (
            adapter.initial_count or control.stage != "DESCEND" or control.count != 3
            or sum(row["count"] for row in adapter.operations) != 10
            or control._repairing or geometry.active is not None or observation.get("safety_stop")
            or report.get("alignment_mode") != "unknown_force_guided_probe"
            or control.total_steps - control._last_progress < 8
        ):
            return
        slots = packet_indices(control)
        if not slots or len(slots) != 3:
            return
        column, start = divmod(slots[0], 20)
        if column not in (0, 3) or start == 0 or start >= 17 or slots != tuple(range(slots[0], slots[0] + 3)):
            return
        if (
            min(geometry.presence[list(slots)]) < .98 or min(geometry.upright[list(slots)]) < .98
            or max(geometry.presence[[slots[0] - 1, slots[-1] + 1]]) > .05
        ):
            return

        position, rotation = control._snapshot_pose(observation)
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        speed = np.asarray(observation.get("observation.velocity", [np.nan]), dtype=float)[:7]
        error = float(np.linalg.norm(position - control._pick))
        angle_cosine = (np.trace(rotation.T @ control._pick_rotation) - 1.) / 2.
        if (
            not np.isfinite(np.r_[pads, speed, error, angle_cosine]).all() or max(pads) >= .10
            or not .0013 <= error <= .003 or angle_cosine < np.cos(.06) or np.linalg.norm(speed) > .05
        ):
            return

        width = 2 * SOURCE_SLOT_PITCH_M + 2 * control.half_size[1]
        gap = float(gap_from_opening(float(observation["observation.state"][7])))
        if not .0004 <= gap - width <= .003:
            return
        xy = grid_group_xy(self.source_three_endpoints, column + 1, start, 3, SOURCE_SLOT_PITCH_M)
        ends = self.source_three_endpoints.reshape(2, 2)
        cross = ends[1] - ends[0]
        cross /= np.linalg.norm(cross)
        along = np.array([-cross[1], cross[0]])
        middle = position + rotation @ PAD_OFFSET
        offset = middle[:2] - xy
        height = middle[2] - control.geometry.cookie_model_z_m
        if (
            abs(float(cross @ offset)) > .0025 or abs(float(along @ offset)) > .0015
            or not .008 <= height <= .012 or abs(float(along @ rotation[:2, 0])) < np.cos(.10)
        ):
            return

        install_pick_pose(control, position, rotation)
        control._advance("CLOSE")
        self.certified_triple_attempt = control.batch_index, report.get("attempt")
        self.emit_neural({
            "event": "complete_stalled_sparse_three_descent_at_measured_grasp_pose",
            "batch": control.batch_index, "slots": list(slots),
            "native_pose_error_m": error, "pad_midpoint_m": middle.tolist(),
            "measured_gripper_gap_m": gap,
        })
