"""Increase first-packet wall clearance when supported rim evidence disagrees."""

import math

import numpy as np

from dual_first_clearance_trial import INSET_M
from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from nominal_target_rim import RIM_SEARCH_STEP_M
from public_controller_readout import policy_controller
from sparse_first_lane_order import SparseFirstLaneOrder


def extra_inset(review, lane_x):
    edges = review.get("edge_scores", ())
    shift = float(review.get("lateral_shift_m") or 0.)
    margin = float(review.get("score_margin") or 0.)
    if (
        review.get("accepted") or len(edges) != 4
        or not all(map(math.isfinite, (*edges, shift, margin, lane_x)))
        or min(edges[:2]) < .18 or min(edges[2:]) < .10 or max(edges[2:]) < .18
        or margin <= 0. or shift * lane_x >= 0.
        or abs(shift) <= INSET_M + RIM_SEARCH_STEP_M
    ):
        return 0.
    return math.copysign(min(abs(shift) - INSET_M, abs(lane_x), INSET_M + RIM_SEARCH_STEP_M), shift)


def matches_initial_rim(box, review):
    if box.get("position_source") != "initial public RGB instance geometry" or box.get("anchor_confirmed"):
        return False
    center = np.asarray(box.get("center"), dtype=float)
    prior = np.asarray(review.get("prior_center_xy_m"), dtype=float)
    return center.shape == (3,) and prior.shape == (2,) and np.allclose(center[:2], prior, rtol=0, atol=1e-6)


class DualFirstVisibleRim(SparseFirstLaneOrder):
    first_inset_reviewed = False

    def start(self, observation):
        self.first_inset_reviewed = False
        super().start(observation)

    def act(self, observation, task=""):
        if not self.first_inset_reviewed:
            self.review_frozen_first_placement()
        return super().act(observation, task)

    def review_frozen_first_placement(self):
        if not self.continuation_installed:
            return
        control = policy_controller(self)
        if (
            control is None or control.stage != "PLACE" or control.phase_steps > 1
            or control.batch_index != 0 or control.count != 5 or control._repairing
            or tuple(getattr(control, "public_target_columns", ())) != COLUMNS
            or control._placement_goal is None
        ):
            return
        self.first_inset_reviewed = True
        review = next((row for row in reversed(self.events)
                       if row.get("event") == "review_first_dual_box_lateral_rim"), {})
        center = np.asarray(control._expected_local_center, dtype=float)
        box = control._target_box_reference or {}
        yaw = float(box.get("yaw", np.nan))
        if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(yaw):
            return
        shift = extra_inset(review, float(center[0]))
        if not shift or self.routed_target != review.get("target_instance"):
            return
        report = control.current_report or {}
        if (
            report.get("grasp_verified") is not True or report.get("count_verified") is not True
            or not matches_initial_rim(box, review)
        ):
            self.emit_neural({
                "event": "decline_frozen_dual_first_inset",
                "grasp_verified": report.get("grasp_verified"),
                "count_verified": report.get("count_verified"),
                "target_position_source": box.get("position_source"),
                "target_anchor_confirmed": box.get("anchor_confirmed"),
                "target_occluded": box.get("occluded"),
            })
            return

        position, rotation = control._placement_goal
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        shifted = np.asarray(position) + shift * axis
        control._expected_local_center = center + [shift, 0., 0.]
        control._placement_goal = shifted, rotation
        report["placement_goal_position"] = shifted.tolist()
        self.emit_neural({
            "event": "inset_dual_first_packet_from_supported_rim",
            "batch": 0, "extra_inset_m": shift, "rim_disagreement_m": review["lateral_shift_m"],
            "box_currently_occluded": bool(box.get("occluded")),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(DualFirstVisibleRim)
