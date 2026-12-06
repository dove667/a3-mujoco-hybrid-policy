"""Reconcile one weak source-slot reading against verified transfer history."""

import os

import numpy as np
import source_xy_policy as source_xy

from dual_target_continuation import install_base_geometry_hook
from final_sparse_singleton_trial import verified_source_removal
from multitarget_policy import configured
from public_controller_readout import policy_controller
from source_xy_prior import SourceXYPrior
from sparse_lane_reference import SparseLaneReference
from upright_grid_runtime import UprightGridReader


def reconcile_one_slot(presence, remaining, current, completed, initial_upright):
    if presence.shape != (80,) or not np.isfinite(presence).all():
        return None
    missing = [slot for slot in remaining if presence[slot] < .95]
    unexpected = [slot for slot in range(80) if slot not in remaining and presence[slot] > .05]
    if len(missing) + len(unexpected) != 1:
        return None
    corrected = presence.copy()
    if missing:
        slot, = missing
        if (
            slot not in current or presence[slot] < .45
            or not np.isfinite(initial_upright[slot]) or initial_upright[slot] < .98
        ):
            return None
        corrected[slot] = .95
    else:
        slot, = unexpected
        neighboring_stock = any(
            other // 20 == slot // 20 and abs(other - slot) == 1 for other in remaining
        )
        if slot not in completed or slot in current or presence[slot] > .12 or not neighboring_stock:
            return None
        corrected[slot] = .05
    return corrected, slot


def corroborate_transfer_history(operations, reports, presence, correction_slot, suppress_residual):
    """Keep full transfer evidence for the batch that owned the corrected residual."""
    relaxed = []
    for index, operation in enumerate(operations):
        slots = tuple(operation["source"]["indices"])
        matched = [
            report for report in reports
            if report["batch_index"] == index and tuple(report.get("indices") or ()) == slots
            and report.get("observed_held_count") == len(slots)
        ]
        if any(verified_source_removal(report) for report in matched):
            continue
        if (
            not suppress_residual or correction_slot in slots or max(presence[list(slots)]) > .05
            or not any(
                bool(report.get("grasp_verified")) and bool(report.get("count_verified"))
                and bool(report.get("actual_opening_reached")) and report.get("release_state") == "valid"
                for report in matched
            )
        ):
            return None
        relaxed.append(index)
    return relaxed


class SparseResidualInventory(SparseLaneReference):
    initial_residual_upright = None

    def reset(self, context):
        self.initial_residual_upright = None
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None or len(helper.control.slots) != 20:
            return
        adapter = helper.control.explicit_packet_adapter
        planned = [index for packet in adapter.operations for index in packet["source"]["indices"]]
        if (
            adapter.initial_count or len(planned) != 20 or len(set(planned)) != 20
            or set(planned) != set(np.flatnonzero(helper.presence >= .95))
        ):
            return
        reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        self.initial_residual_upright = reader.read(observation)

    def maybe_refresh_source(self, observation):
        super().maybe_refresh_source(observation)
        if self.initial_residual_upright is not None:
            self.reconcile_late_inventory(observation)

    def reconcile_late_inventory(self, observation):
        helper = self.variable_geometry_helper
        if helper is None or helper.last_refresh_rejection not in (
            "completed_source_still_predicted_present", "planned_presence_or_posture_uncertain",
        ):
            return

        control = helper.control
        batch = control.batch_index
        operations = control.explicit_packet_adapter.operations
        if (
            batch == 0 or control.stage != "SELECT" or control.current_report is not None
            or control.ledger["attempts"] or observation.get("safety_stop")
            or not helper.can_refresh(observation)
        ):
            return
        current = tuple(control.ledger["planned_indices"])
        remaining = {slot for row in operations[batch:] for slot in row["source"]["indices"]}
        consumed = {slot for row in operations[:batch] for slot in row["source"]["indices"]}
        if (
            current != tuple(operations[batch]["source"]["indices"]) or not current
            or len(remaining) > 5 or consumed & remaining or set(control.completed_indices) != consumed
        ):
            return

        motor = len(self.executed_actions)
        rejected = next((
            event for event in reversed(self.events)
            if event.get("event") == "reject_public_variable_source_refresh" and event["batch"] == batch
        ), None)
        if rejected is None or rejected["motor_index"] != motor:
            return
        presence = np.asarray(rejected["presence"], dtype=float)
        posture = np.asarray(rejected["conditional_upright"], dtype=float)
        if np.min(posture[list(current)]) < helper.upright_threshold:
            return
        result = reconcile_one_slot(presence, remaining, current, consumed, self.initial_residual_upright)
        if result is None:
            return

        revised, slot = result
        corroborated = corroborate_transfer_history(
            operations[:batch], control.batch_reports, presence, slot, revised[slot] < presence[slot],
        )
        if corroborated is None:
            return
        endpoints = rejected["endpoints"]
        if helper.refresh(observation, endpoints, revised, posture):
            source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, revised)
            self.emit_neural({
                "event": "reconcile_sparse_source_slot_from_verified_history", "batch": batch,
                "slot": slot, "remaining_slots": sorted(remaining),
                "original_presence": float(presence[slot]), "admitted_presence": float(revised[slot]),
                "earlier_batches_corroborated_by_absent_source": corroborated,
            })


class SparseInitialLongitudinal(SparseResidualInventory):
    """Correct a provisional first placement using the independently seen empty box."""

    def start(self, observation):
        self.first_longitudinal_reviewed = False
        super().start(observation)

    def act(self, observation, task=""):
        if self.initial_rim_xy is not None and not self.first_longitudinal_reviewed:
            self.review_first_longitudinal_placement(observation)
        return super().act(observation, task)

    def review_first_longitudinal_placement(self, observation):
        control = policy_controller(self)
        if (
            control is None or control.batch_index != 0 or control.count != 5
            or control.stage != "PLACE" or control.phase_steps > 1
            or control._placement_goal is None or control._repairing or observation.get("safety_stop")
        ):
            return
        self.first_longitudinal_reviewed = True
        reference = control._target_box_reference or {}
        diagnostics = reference.get("pose_diagnostics") or {}
        front = diagnostics.get("front") or {}
        wrist = diagnostics.get("left_wrist") or {}
        report = control.current_report or {}
        if (
            bool(reference.get("anchor_confirmed")) or reference.get("pose_camera") != "front+left_wrist"
            or float(front.get("forward_median_px", np.inf)) > 3.
            or float(wrist.get("forward_median_px", 0.)) < 8.
            or not bool(report.get("grasp_verified")) or not bool(report.get("count_verified"))
        ):
            return
        initial_scene = next((row.get("coarse") for row in self.events
                              if row.get("event") == "initial_public_target_scene"), None)
        if not initial_scene or initial_scene.get("instance_count") != 1:
            return
        coarse = np.asarray(initial_scene["instances"][0].get("center_xy_m"), dtype=float)
        center = np.asarray(reference.get("center"), dtype=float)
        yaw = float(reference.get("yaw", np.nan))
        if coarse.shape != (2,) or center.shape != (3,) or not np.isfinite(np.r_[coarse, center, yaw]).all():
            return

        lateral = np.array([np.cos(yaw), np.sin(yaw)])
        longitudinal = np.array([-lateral[1], lateral[0]])
        residual = self.initial_rim_xy - center[:2]
        offset = float(longitudinal @ residual)
        if (
            not -.016 <= offset <= -.008 or abs(lateral @ residual) > .004
            or np.linalg.norm(self.initial_rim_xy - coarse) > .007
        ):
            return

        goal, rotation = control._placement_goal
        shift = max(-.010, offset)
        axis = np.r_[longitudinal, 0.]
        corrected = np.asarray(goal) + shift * axis
        local = np.asarray(control._expected_local_center, dtype=float)
        width = float(control._held_width or np.nan)
        held_center = np.asarray(control._held_center_local, dtype=float)
        held_rotation = np.asarray(control._held_cookie_local, dtype=float)
        if (
            local.shape != (3,) or held_center.shape != (3,) or held_rotation.shape != (3, 3)
            or not np.isfinite(np.r_[local, held_center, held_rotation.ravel(), width]).all() or width <= 0.
        ):
            return
        footprint = np.asarray(control.half_size, dtype=float).copy()
        footprint[1] = width / 2
        center_y = float(longitudinal @ ((corrected + rotation @ held_center)[:2] - self.initial_rim_xy))
        radius_y = float(np.abs(axis @ rotation @ held_rotation) @ footprint)
        geometry = control.geometry
        clearance = geometry.target_bin_half_size_m[1] - geometry.bin_wall_thickness_m - abs(center_y) - radius_y
        if clearance < .002:
            return
        control._expected_local_center = local + [0., shift, 0.]
        control._placement_goal = corrected, rotation
        report["placement_goal_position"] = corrected.tolist()
        self.emit_neural({
            "event": "reserve_sparse_later_rows_from_initial_longitudinal_reference", "batch": 0,
            "applied_shift_m": shift, "initial_minus_provisional_longitudinal_m": offset,
            "initial_reference_wall_margin_m": float(clearance),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseInitialLongitudinal)
