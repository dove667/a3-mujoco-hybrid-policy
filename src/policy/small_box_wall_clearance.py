"""Add arrival clearance for the final native five-cookie batch in a small box."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from integrated_placement_policy import IntegratedPlacementPolicy
from multitarget_policy import configured
from placement_contact_recovery import PlacementContactRecovery
from public_controller_readout import policy_controller
from controllers.two5_inner.observation_path import PathFeasibility, PublicPathIK


MAX_INSET_M = .0035
MINIMUM_INSET_M = .0005
NEIGHBOR_MARGIN_M = .001
INSET_STEPS = 5


def payload_projection(report, position, rotation, box, half_size, width_m):
    """Project the public placement geometry onto the box's across-column axis."""
    yaw = float(box.get("yaw", 0.))
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    center = np.asarray(report.get("planning_held_center_tool"), dtype=float)
    orientation = np.asarray(report.get("planning_held_rotation_tool"), dtype=float)
    box_center = np.asarray(box.get("center"), dtype=float)
    if center.shape != (3,) or box_center.shape != (3,) or orientation.shape != (3, 3):
        return None
    if not all(np.isfinite(values).all() for values in (center, orientation, box_center)):
        return None
    half = np.asarray(half_size, dtype=float).copy()
    half[1] = width_m / 2
    x = float(axis @ (np.asarray(position) + rotation @ center - box_center))
    radius = float(abs(axis @ rotation @ orientation) @ half)
    return axis, x, radius


def inset_distance(x, extent, previous_x, previous_extent, inner_half, position_error):
    margin = inner_half - abs(x) - extent
    neighbor_clearance = abs(x - previous_x) - extent - previous_extent
    # Compare the nominal clearance with the reported full position error.
    inset = min(MAX_INSET_M, position_error - margin, neighbor_clearance - NEIGHBOR_MARGIN_M)
    if x * previous_x >= 0. or inset < MINIMUM_INSET_M:
        inset = 0.
    return inset, margin, neighbor_clearance


class SmallBoxWallClearance(IntegratedPlacementPolicy):
    native_wall_servo = None
    wall_hover_target = None
    wall_contact_recovery = None
    inset_finished = False
    inset_action = None
    inset_remaining = 0
    first_rim_reviewed = False

    def act(self, observation, task=""):
        if not self.inset_finished:
            control = policy_controller(self)
            if (control is not None and control.stage == "PLACE"
                    and len(control.slots) == 10
                    and list(control.batch_sizes) == [5, 5] and not control._repairing
                    and getattr(control, "explicit_packet_adapter", None) is None):
                if control.batch_index == 0 and not self.first_rim_reviewed:
                    self.first_rim_reviewed = True
                    self.review_first_lane_rim(control, observation)
                elif control.batch_index == 1:
                    self.inset_finished = True
                    self.review_placement(control, observation)
        return super().act(observation, task)

    def review_first_lane_rim(self, control, observation):
        box = control._target_box_reference or {}
        report = control.current_report or {}
        wrist_rim = box.get("pose_diagnostics", {}).get("left_wrist", {})
        if (
            not box.get("visible") or box.get("occluded") or box.get("anchor_confirmed")
            or box.get("center") is None or box.get("yaw") is None or box.get("confidence", 0.) >= .75
            or wrist_rim.get("reverse_median_px", 0.) < 8. or control._placement_goal is None
            or report.get("grasp_verified") is not True or report.get("count_verified") is not True
        ):
            return
        scene = next((row for row in self.events if row.get("event") == "initial_public_target_scene"), None)
        if scene is None or scene["refined"]["instance_count"] != 1 or scene["coarse"]["instance_count"] != 1:
            return
        before = scene["refined"]["instances"][0]
        expected_empty = before["occupied_slot_probabilities"][:10]
        if (
            len(expected_empty) != 10 or any(probability >= .05 for probability in expected_empty)
            or before.get("axis_source") != "observed_long_axis"
            or before.get("contour_rectangle_area_fraction", 0.) < .88
            or before.get("center_change_m", .01) > .0035
        ):
            return
        yaw = float(box["yaw"])
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        along_row = np.array([-axis[1], axis[0]])
        delta = np.asarray(before["center_xy_m"]) - np.asarray(box["center"][:2])
        across = float(axis[:2] @ delta)
        angle = (before["yaw_rad_mod_pi"] - yaw + np.pi / 2) % np.pi - np.pi / 2
        lane = float(control._expected_local_center[0])
        if not .0025 <= across * np.sign(lane) <= .006 or abs(along_row @ delta) > .004 or abs(angle) > .08:
            return
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        rim = box["center"][2] + control.geometry.target_bin_wall_height_m
        if (not np.isfinite(np.r_[wrist, pads]).all() or wrist[2] < rim + .020
                or min(pads) < .25 or max(pads) > 3.):
            return
        target, rotation = control._placement_goal
        corrected = np.asarray(target) + across * axis
        hover = wrist + float(axis @ (corrected - wrist)) * axis
        if not self.wall_descent_reachable(control, observation, hover, corrected, rotation):
            return
        control._placement_goal = (corrected, np.asarray(rotation).copy())
        center = np.asarray(box["center"]) + across * axis
        control._target_box_reference = {**box, "center": center.tolist()}
        report.update(placement_goal_position=corrected.tolist(), target_box_reference=control._target_box_reference)
        self.native_wall_control = control
        self.native_wall_servo = control._servo
        self.wall_hover_target = hover
        self.wall_contact_offset = 0.
        control._servo = self.wall_servo
        self.emit_neural({
            "event": "reserve_small_box_first_lane_from_initial_rim", "batch": control.batch_index,
            "across_row_shift_m": across, "wrist_rim_residual_px": wrist_rim["reverse_median_px"],
        })

    def review_placement(self, control, observation):
        self.native_wall_control = control
        scene = next((row["refined"] for row in self.events
                      if row.get("event") == "initial_public_target_scene"), None)
        if scene is None or scene["instance_count"] != 1:
            return self.emit_review("One public target is required")
        occupied = scene["instances"][0]["occupied_slot_probabilities"][:10]
        if len(occupied) != 10 or any(p >= .05 for p in occupied):
            return self.emit_review("Initial target slots were not all observed empty")
        if control._placement_goal is None:
            return self.emit_review("Native placement goal is unavailable")
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        if not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 3.:
            return self.emit_review("Public bilateral pad force is outside the loaded range")
        report = control.current_report or {}
        target, rotation = control._placement_goal
        offset, reason, geometry = self.clearance_offset(target, rotation, report)
        if offset is None:
            self.emit_review(reason, **geometry)
            if geometry:
                self.review_wall_hover(control, observation, target, rotation, geometry)
            return
        shifted = np.asarray(target) + offset
        control._placement_goal = (shifted, np.asarray(rotation).copy())
        report["placement_goal_position"] = shifted.tolist()
        self.inset_action = offset / (control.translation_scale * INSET_STEPS)
        self.inset_remaining = INSET_STEPS
        self.native_wall_servo = control._servo
        control._servo = self.wall_servo
        self.emit_neural({
            "event": "inset_small_box_second_packet_before_descent",
            "batch": control.batch_index, "world_shift_m": offset.tolist(), **geometry,
        })

    def emit_review(self, reason, **geometry):
        self.emit_neural({"event": "decline_public_small_box_wall_inset", "reason": reason, **geometry})

    def clearance_offset(self, target, rotation, report):
        control = self.native_wall_control
        box = control._target_box_reference or {}
        if not box.get("visible") or box.get("occluded") or float(box.get("confidence") or 0.) < .65:
            return None, "Current public rim pose is unreliable", {}
        box_error = float(box.get("position_error_m") or 0.)
        if not np.isfinite(box_error) or box_error <= 0.:
            return None, "Current public rim uncertainty is unavailable", {}
        if (report.get("grasp_verified") is not True or report.get("count_verified") is not True):
            return None, "Current public grasp and count are unverified", {}
        width = control._held_width
        if width is None or not np.isfinite(width) or width <= 0.:
            return None, "Public gripper width is unavailable", {}
        estimate = payload_projection(report, target, rotation, box, control.half_size, width)
        if estimate is None:
            return None, "Current planned payload envelope is unavailable", {}
        previous = next((row for row in reversed(control.batch_reports)
                         if row.get("batch_index") == 0 and row.get("release_state") == "valid"
                         and row.get("count_verified") is True), None)
        if previous is None:
            return None, "Previous count and release are unverified", {}
        first_position = previous.get("placement_goal_position")
        first_rotation = np.asarray(previous.get("placement_goal_rotation"), dtype=float)
        first_width = previous.get("release_actual_width_m")
        if (first_position is None or first_rotation.shape != (3, 3)
                or first_width is None or not np.isfinite(first_width) or first_width <= 0.):
            return None, "Previous placement envelope is unavailable", {}
        neighbor = payload_projection(previous, first_position, first_rotation, box, control.half_size, first_width)
        if neighbor is None:
            return None, "Previous projected payload envelope is unavailable", {}
        axis, x, extent = estimate
        _, previous_x, previous_extent = neighbor
        inner_half = float(control.geometry.target_bin_half_size_m[0]
                           - control.geometry.bin_wall_thickness_m)
        distance, margin, separation = inset_distance(
            x, extent, previous_x, previous_extent, inner_half, box_error,
        )
        geometry = {
            "payload_center_x_m": x, "payload_half_extent_x_m": extent,
            "previous_center_x_m": previous_x, "previous_half_extent_x_m": previous_extent,
            "inner_half_x_m": inner_half, "nominal_wall_margin_m": margin,
            "neighbor_clearance_m": separation, "public_box_error_m": box_error,
        }
        if not distance:
            return None, "Wall margin or neighboring packet spacing does not support an inset", geometry
        return -np.sign(x) * distance * axis, None, geometry

    def review_wall_hover(self, control, observation, target, rotation, geometry):
        box = control._target_box_reference
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        yaw = float(box["yaw"])
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        prior = next((
            row.get("target_box_reference") for row in control.batch_reports
            if row.get("batch_index") == 0 and row.get("release_state") == "valid"
            and row.get("count_verified") is True
        ), None)
        inset = self.inset_for_rim_disagreement(box, prior, axis, geometry)
        raw_margin = None
        if np.any(inset):
            raw_margin = self.raw_payload_wall_margin(control, target, rotation, prior, geometry)
            if raw_margin is not None:
                required = geometry["public_box_error_m"] + .0005 - raw_margin
                safe_limit = min(.008, geometry["neighbor_clearance_m"] - NEIGHBOR_MARGIN_M)
                if np.linalg.norm(inset) < required <= safe_limit:
                    inset = -np.sign(geometry["payload_center_x_m"]) * required * axis
        target = np.asarray(target) + inset
        lateral_error = float(axis @ (wrist - target))
        outside_error = lateral_error * np.sign(geometry["payload_center_x_m"])
        rim = box["center"][2] + control.geometry.target_bin_wall_height_m
        if (
            not np.isfinite(wrist).all() or wrist[2] < rim + .020
            or not .003 <= outside_error <= .016
            or geometry["nominal_wall_margin_m"] >= outside_error + geometry["public_box_error_m"]
        ):
            return
        hover = wrist - lateral_error * axis
        if not self.wall_descent_reachable(control, observation, hover, target, rotation):
            return
        if np.any(inset):
            control._placement_goal = (target, np.asarray(rotation).copy())
            control.current_report["placement_goal_position"] = target.tolist()
        self.wall_hover_target = hover
        self.wall_contact_offset = min(
            MAX_INSET_M,
            geometry["neighbor_clearance_m"] - float(np.linalg.norm(inset)) - NEIGHBOR_MARGIN_M,
        )
        self.native_wall_servo = control._servo
        control._servo = self.wall_servo
        self.emit_neural({
            "event": "align_small_box_above_rim_before_descent",
            "batch": control.batch_index, "lateral_error_m": lateral_error,
            "nominal_wall_margin_m": geometry["nominal_wall_margin_m"],
            "inset_from_rim_disagreement_m": inset.tolist(),
            "raw_payload_wall_margin_m": raw_margin,
        })

    @staticmethod
    def wall_descent_reachable(control, observation, hover, target, rotation):
        check = PathFeasibility(control.config)
        ik = PublicPathIK(check.model, control.config)
        nodes = [
            dict(name=name, position=position, rotation=rotation, opening=control.actual_opening,
                 carrying=True, box_key="target_box")
            for name, position in (("small_box_lateral_hover", hover), ("small_box_descent", target))
        ]
        reach = ik.check_ik_path(observation, nodes, position_tolerance_m=.0025, rotation_tolerance_rad=.07)
        return reach["state"] == "reachable"

    def raw_payload_wall_margin(self, control, target, rotation, prior, geometry):
        measurements = [
            row for row in self.events if row.get("event") == "reference_neural_payload_pose"
            and row.get("batch") == control.batch_index and row.get("stage") == "TRANSPORT"
            and 0 <= control.total_steps - row["step"] <= 65 and row.get("visibility_gate", 0.) >= .8
        ][-2:]
        if len(measurements) != 2 or measurements[0]["measurement_id"] == measurements[1]["measurement_id"]:
            return None
        reference = {**control._target_box_reference, "center": prior["center"]}
        direction = np.sign(geometry["payload_center_x_m"])
        edge_positions = []
        for row in measurements:
            raw = {
                "planning_held_center_tool": row["raw_center_tool"],
                "planning_held_rotation_tool": row["raw_rotation_tool"],
            }
            envelope = payload_projection(raw, target, rotation, reference, control.half_size, control._held_width)
            if envelope is None:
                return None
            _, x, extent = envelope
            edge_positions.append(direction * x + extent)
        if abs(edge_positions[1] - edge_positions[0]) > .003:
            return None
        return geometry["inner_half_x_m"] - max(edge_positions)

    @staticmethod
    def inset_for_rim_disagreement(box, prior, axis, geometry):
        if (
            not prior or not prior.get("anchor_confirmed") or not prior.get("visible")
            or prior.get("occluded") or float(prior.get("confidence") or 0.) < .80
            or prior.get("center") is None or prior.get("yaw") is None
        ):
            return np.zeros(3)
        center_shift = np.asarray(box["center"]) - np.asarray(prior["center"])
        direction = np.sign(geometry["payload_center_x_m"])
        outward = float(axis @ center_shift) * direction
        along_row = float(np.array([-axis[1], axis[0], 0.]) @ center_shift)
        if not .003 <= outward <= .009 or abs(along_row) > .004 or abs(box["yaw"] - prior["yaw"]) > .08:
            return np.zeros(3)
        inset = min(MAX_INSET_M, outward, geometry["neighbor_clearance_m"] - NEIGHBOR_MARGIN_M)
        return -direction * max(0., inset) * axis

    def wall_servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.native_wall_control
        if control.stage == "PLACE" and self.wall_hover_target is not None:
            action, reached = self.native_wall_servo(observation, self.wall_hover_target, rotation, .003, .001)
            if reached:
                self.wall_hover_target = None
                control._waypoint_reached()
                if self.wall_contact_offset >= MINIMUM_INSET_M:
                    self.wall_contact_recovery = PlacementContactRecovery(
                        control, self.wall_contact_offset, self.emit_neural, contact_confirmation_steps=2,
                    )
                else:
                    control._servo = self.native_wall_servo
                    self.native_wall_servo = None
            return action, False
        if control.stage == "PLACE" and control.batch_index == 1 and self.inset_remaining:
            action = control._hold()
            action[:3] = self.inset_action
            self.inset_remaining -= 1
            return action, False
        return self.native_wall_servo(observation, target, rotation, speed, tolerance)

    def restore_wall_servo(self):
        if self.wall_contact_recovery is not None:
            self.wall_contact_recovery.restore()
            self.wall_contact_recovery = None
        if self.native_wall_servo is not None:
            self.native_wall_control._servo = self.native_wall_servo
            self.native_wall_servo = None
        self.inset_finished = False
        self.inset_action = None
        self.inset_remaining = 0
        self.wall_hover_target = None
        self.first_rim_reviewed = False

    def reset(self, context):
        self.restore_wall_servo()
        super().reset(context)

    def close(self):
        self.restore_wall_servo()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallBoxWallClearance)
