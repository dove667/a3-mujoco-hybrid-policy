"""Maintain clearance across pauses in a verified sparse singleton transfer."""

from collections import deque

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from small_box_wall_clearance import payload_projection
from sparse_first_lane_order import SparseFirstLaneOrder
from sparse_terminal_joint_bridge import LoadedJointPlanner
from variable_neural_geometry import packet_indices
from vertical_first_transport import VerticalFirstTransport


def longitudinal_rim_offset(reference, lateral_axis):
    """Measure a small longitudinal innovation from an agreeing public rim fit."""
    fit = reference.get("update_rejected") or {}
    if (
        not reference.get("anchor_confirmed") or reference.get("pose_camera") != "front+left_wrist"
        or reference.get("occluded") or float(reference.get("visible_rim_fraction", 0.)) < .90
        or fit.get("reason") != "static box observation agrees with the current anchor"
    ):
        return 0.
    old_center, seen_center = (np.asarray(value, dtype=float) for value in (
        reference.get("center"), fit.get("candidate_center"),
    ))
    yaw = float(reference.get("yaw", np.nan))
    seen_yaw = float(fit.get("candidate_yaw", np.nan))
    if (
        old_center.shape != (3,) or seen_center.shape != (3,)
        or not np.isfinite(np.r_[old_center, seen_center, yaw, seen_yaw]).all()
    ):
        return 0.
    dx = seen_center - old_center
    forward = np.cross([0., 0., 1.], lateral_axis)
    offset = float(forward @ dx)
    yaw_change = (seen_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    if (
        not .004 <= abs(offset) <= .006 or abs(lateral_axis @ dx) > .0025
        or abs(dx[2]) > .001 or abs(yaw_change) > .035
    ):
        return 0.
    return offset


class CorrectedSingletonTransport(VerticalFirstTransport):
    MINIMUM_RISE_M = .052
    MAXIMUM_RISE_M = .080
    MAXIMUM_STEPS = 360
    PAUSE_STAGES = {"SLIP_RECHECK", "SLIP_VIEW", "PREPLACE_OBSERVE"}
    packet_name = "singleton"

    def __init__(self, control, events, emit, observation):
        self.events = events
        self.joint_seed = np.asarray(observation["observation.state"][:7], dtype=float).copy()
        self.joint_planner = None
        self.pending_joint_action = None
        self.last_pair_review = None
        self.last_pair_approach = None
        super().__init__(control, emit)

    def payload_verified(self, report):
        control = self.control
        if (
            control.count != 1 or report.get("observed_held_count") != 1
            or report.get("grasp_verified") is not True or report.get("count_verified") is not True
            or report.get("quantity_verified") is not True
        ):
            return False
        slots = packet_indices(control)
        return any(
            event.get("event") == "correct_unreachable_neural_singleton_descent"
            and event.get("batch") == control.batch_index and event.get("attempt") == report.get("attempt")
            and tuple(event["slots"]) == slots
            for event in reversed(self.events)
        )


    def eligible(self, report, pads):
        return (
            not self.control._repairing and self.payload_verified(report)
            and min(pads) >= .25 and max(pads) <= 2.5
        )

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        key = control.batch_index, report.get("attempt")
        if control.stage == "PLACE" and self.last_pair_review != key:
            target = self.review_last_pair(key, report, observation, target, rotation)
        if self.last_pair_approach is not None:
            if control.stage == "PLACE" and self.last_pair_approach["key"] == key:
                return self.approach_last_pair(observation, speed)
            self.last_pair_approach = None
        staged = self.active
        if staged is not None and staged["key"] != key:
            self.active = staged = None
        if control.stage in self.PAUSE_STAGES and staged is not None:
            staged["paused"] = True
            return self.original_servo(observation, target, rotation, speed, tolerance)
        if control.stage != "TRANSPORT" or key[1] is None or key in self.interrupted:
            self.active = None
            return self.original_servo(observation, target, rotation, speed, tolerance)

        pads = np.asarray(observation["observation.force"])[12:14]
        if pads.shape != (2,) or not np.isfinite(pads).all():
            if staged is not None:
                return self.recover()
            return self.original_servo(observation, target, rotation, speed, tolerance)

        position, actual_rotation = control._snapshot_pose(observation)
        if staged is None:
            if not self.eligible(report, pads) or not self.begin(key, position, actual_rotation, target):
                return self.original_servo(observation, target, rotation, speed, tolerance)
            staged = self.active

        staged["weak_contacts"] = staged["weak_contacts"] + 1 if max(pads) < .10 else 0
        if (
            not self.payload_verified(report) or staged["weak_contacts"] >= 2 or max(pads) > 8.
            or control.total_steps - staged["started"] >= self.MAXIMUM_STEPS
        ):
            return self.recover()

        if staged.pop("paused", False):
            self.restart_lift(staged, position, actual_rotation)
            self.emit({
                "event": f"resume_guarded_{self.packet_name}_after_observation",
                "batch": key[0], "attempt": key[1], "wrist_height_m": float(position[2]),
            })
        elif (
            staged["phase"] != "raise" and "joint_crossing" not in staged
            and position[2] < staged["origin"][2] - self.MAXIMUM_TRANSLATION_DROP_M
        ):
            self.restart_lift(staged, position, actual_rotation)

        origin = staged["origin"]
        if staged["phase"] == "raise":
            initial = staged["initial_rotation"]
            if not self.reached(position, actual_rotation, origin, initial):
                action, _ = self.original_servo(observation, origin, initial, min(speed, .003), tolerance)
                return action, False
            staged["phase"] = "translate"
            control._waypoint_reached()

        hover = np.r_[target[:2], origin[2]]
        if staged["phase"] == "translate":
            if "joint_crossing" not in staged and not staged.get("joint_path_checked"):
                staged["joint_path_checked"] = True
                self.prepare_joint_crossing(staged, observation, target, rotation)
            if "joint_crossing" in staged:
                if min(pads) < .15:
                    return self.recover()
                return self.follow_joint_crossing(staged, observation)
            initial = staged["initial_rotation"]
            if not self.reached(position, actual_rotation, hover, initial):
                action, _ = self.original_servo(observation, hover, initial, min(speed, .003), tolerance)
                return action, False
            staged["phase"] = "orient"
            control._waypoint_reached()
            self.emit({"event": f"turn_{self.packet_name}_over_target", "batch": key[0], "attempt": key[1]})

        action, reached = self.original_servo(observation, hover, rotation, min(speed, .002), tolerance)
        return action, reached and self.reached(position, actual_rotation, hover, rotation)

    def review_last_pair(self, key, report, observation, target, rotation):
        control = self.control
        if len(control.slots) != 10 or control.batch_index != 3 or control.count != 2 or key[1] is None:
            return target
        self.last_pair_review = key
        if (
            control.phase_steps > 2 or control._repairing or control._placement_goal is None
            or not bool(report.get("grasp_verified")) or not bool(report.get("count_verified"))
        ):
            self.emit_last_pair_decline(
                "placement or grasp unavailable", phase_steps=int(control.phase_steps),
                grasp_verified=bool(report.get("grasp_verified")), count_verified=bool(report.get("count_verified")),
            )
            return target
        operations = control.explicit_packet_adapter.operations
        if tuple(row["count"] for row in operations) != (4, 1, 3, 2):
            return target
        lane = operations[-1]["target_column"]
        if operations[1]["target_column"] == lane or operations[2]["target_column"] != lane:
            return target
        released = {
            row["batch_index"] for row in control.batch_reports
            if bool(row.get("count_verified")) and row.get("release_state") == "valid"
        }
        if not {1, 2} <= released:
            self.emit_last_pair_decline("previous releases unavailable", released_batches=sorted(released))
            return target

        width = control._held_width
        if width is None or not np.isfinite(width) or width <= 0.:
            self.emit_last_pair_decline("held width unavailable")
            return target
        reference = control._target_box_reference or {}
        placement_pose = {
            "planning_held_center_tool": report.get("planning_held_center_tool", control._held_center_local),
            "planning_held_rotation_tool": report.get("planning_held_rotation_tool", control._held_cookie_local),
        }
        projected = payload_projection(placement_pose, target, rotation, reference, control.half_size, width)
        if projected is None:
            self.emit_last_pair_decline("payload projection unavailable")
            return target
        axis, x, radius = projected
        geometry = control.geometry
        inner_half = float(geometry.target_bin_half_size_m[0] - geometry.bin_wall_thickness_m)
        margin = inner_half - abs(x) - radius
        local = np.asarray(control._expected_local_center, dtype=float)
        if (
            local.shape != (3,) or not np.isfinite(local).all() or x * local[0] <= 0.
            or not np.isfinite(margin) or margin < .002
        ):
            self.emit_last_pair_decline(
                "remaining wall clearance too small or lane uncertain",
                projected_lateral_m=x, projected_wall_clearance_m=margin,
            )
            return target

        shift = np.copysign(min(.003, margin - .0015), x)
        shifted = np.asarray(target) + shift * axis
        longitudinal = longitudinal_rim_offset(reference, axis)
        if longitudinal:
            forward = np.cross([0., 0., 1.], axis)
            held_center = np.asarray(placement_pose["planning_held_center_tool"])
            held_rotation = np.asarray(placement_pose["planning_held_rotation_tool"])
            planned_center = shifted + rotation @ held_center
            footprint = np.asarray(control.half_size, dtype=float).copy()
            footprint[1] = width / 2
            radius_y = float(np.abs(forward @ rotation @ held_rotation) @ footprint)
            center_y = float(forward @ (planned_center - reference["center"]))
            inner_length = float(geometry.target_bin_half_size_m[1] - geometry.bin_wall_thickness_m)
            wall_margin_y = inner_length - radius_y - max(abs(center_y), abs(center_y + longitudinal))
            if wall_margin_y >= .0015 and self.stage_last_pair(
                key, observation, forward * longitudinal, held_center, held_rotation, footprint,
            ):
                shifted = shifted + longitudinal * forward
                self.emit({
                    "event": "correct_final_sparse_pair_longitudinal_rim_offset",
                    "batch": key[0], "longitudinal_shift_m": longitudinal,
                    "nominal_longitudinal_wall_margin_m": wall_margin_y,
                })
            else:
                longitudinal = 0.
        control._expected_local_center = local + [shift, longitudinal, 0.]
        control._placement_goal = shifted, np.asarray(rotation).copy()
        report["placement_goal_position"] = shifted.tolist()
        self.emit({
            "event": "separate_final_sparse_pair_from_opposite_lane", "batch": key[0],
            "lateral_shift_m": float(shift), "nominal_wall_margin_after_m": float(margin - abs(shift)),
        })
        return shifted

    def stage_last_pair(self, key, observation, offset, held_center, held_rotation, footprint):
        control = self.control
        position, rotation = control._snapshot_pose(observation)
        pads = np.asarray(observation["observation.force"])[12:14]
        geometry = control.geometry
        rim = float(control._target_box_reference["center"][2]) + geometry.target_bin_wall_height_m
        payload_bottom = (position + rotation @ held_center)[2] - abs((rotation @ held_rotation)[2]) @ footprint
        if (
            not np.isfinite(payload_bottom) or payload_bottom < rim + .002
            or pads.shape != (2,) or not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 4.
            or observation.get("safety_stop")
        ):
            return False
        self.last_pair_approach = {
            "key": key, "target": position + offset, "rotation": rotation.copy(), "step": control.total_steps,
        }
        return True

    def approach_last_pair(self, observation, speed):
        control = self.control
        approach = self.last_pair_approach
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            pads.shape != (2,) or not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 4.
            or control.total_steps - approach["step"] > 24 or observation.get("safety_stop")
        ):
            self.last_pair_approach = None
            control._b2_begin("verified sparse pair did not complete its clear high approach")
            return control._hold(), False
        action, reached = self.original_servo(
            observation, approach["target"], approach["rotation"], min(speed, .004), .0009,
        )
        if reached:
            self.last_pair_approach = None
            control._waypoint_reached()
            self.emit({
                "event": "complete_sparse_pair_longitudinal_approach",
                "batch": control.batch_index, "staging_steps": control.total_steps - approach["step"],
            })
        return action, False

    def emit_last_pair_decline(self, reason, **details):
        self.emit({"event": "decline_final_sparse_pair_clearance", "reason": reason, **details})

    def prepare_joint_crossing(self, staged, observation, target, rotation):
        control = self.control
        box = control._target_box_reference or {}
        center = np.asarray(box.get("center"), dtype=float)
        center_tool, pad = self.crossing_payload_center()
        held_center = np.asarray(center_tool, dtype=float)
        held_rotation = np.asarray(control._held_cookie_local, dtype=float)
        if (
            center.shape != (3,) or held_center.shape != (3,) or held_rotation.shape != (3, 3)
            or not (np.isfinite(center).all() and np.isfinite(held_center).all()
                    and np.isfinite(held_rotation).all())
        ):
            return
        half_extent = np.abs(held_rotation) @ self.loaded_half_size() + pad
        envelope = np.column_stack((held_center - half_extent, held_center + half_extent))
        state = np.asarray(observation["observation.state"], dtype=float)
        if state.shape != (16,) or not np.isfinite(state).all():
            return

        if self.joint_planner is None:
            self.joint_planner = LoadedJointPlanner(control.config)
        crossing = next(self.joint_planner.clear_crossings(
            observation, target, rotation, envelope, (self.joint_seed,), box,
        ), None)
        if crossing is None:
            self.emit({"event": f"no_clear_{self.packet_name}_joint_crossing", "batch": staged["key"][0]})
            return
        waypoints, margin, hover = crossing
        staged["joint_crossing"] = deque(waypoints)
        staged["joint_hover"] = hover, np.asarray(rotation).copy()
        staged["right_hold"] = state[8:].copy()
        self.emit({
            "event": f"begin_{self.packet_name}_joint_crossing", "batch": staged["key"][0],
            "steps": len(waypoints), "planned_rim_margin_m": margin, "target_hover_m": hover.tolist(),
        })

    def loaded_half_size(self):
        return np.asarray(self.control.half_size)

    def crossing_payload_center(self):
        return self.control._held_center_local, .003

    def follow_joint_crossing(self, staged, observation):
        control = self.control
        waypoint = staged["joint_crossing"][0]
        joint = np.asarray(observation["observation.state"][:7], dtype=float)
        reached = np.max(np.abs(waypoint - joint)) <= .05
        if reached and len(staged["joint_crossing"]) > 1:
            staged["joint_crossing"].popleft()
            waypoint = staged["joint_crossing"][0]
            reached = False
            control._waypoint_reached()
        self.pending_joint_action = np.r_[waypoint, np.clip(control.opening, 0., 1.), staged["right_hold"]]
        position, rotation = control._snapshot_pose(observation)
        hover, goal_rotation = staged["joint_hover"]
        if reached and self.reached(position, rotation, hover, goal_rotation):
            self.emit({"event": f"reach_{self.packet_name}_joint_hover", "batch": staged["key"][0]})
            return control._hold(), True
        return control._hold(), False

    def restart_lift(self, staged, position, rotation):
        staged.pop("joint_path_checked", None)
        staged.pop("joint_crossing", None)
        staged["origin"][:2] = position[:2]
        staged["initial_rotation"] = rotation.copy()
        staged["phase"] = "raise"
        self.control._waypoint_reached()


class CertifiedSparseTransport(CorrectedSingletonTransport):
    def __init__(self, control, events, emit, observation, attempt_key, count):
        self.attempt_key = attempt_key
        self.count = count
        self.packet_name = {2: "sparse_pair", 3: "sparse_triple"}[count]
        super().__init__(control, events, emit, observation)

    def payload_verified(self, report):
        width = self.control._held_width
        return (
            (self.control.batch_index, report.get("attempt")) == self.attempt_key
            and width is not None and np.isfinite(width) and width > 0
            and self.control.count == report.get("observed_held_count") == self.count
            and report.get("grasp_verified") is True and report.get("count_verified") is True
            and report.get("quantity_verified") is True
        )

    def loaded_half_size(self):
        half = super().loaded_half_size().copy()
        half[1] = self.control._held_width / 2
        return half

    def crossing_payload_center(self):
        center, pad = super().crossing_payload_center()
        if center is not None:
            return center, pad
        # The checked pick pose provides the same tool-relative center used by native placement.
        return self.control._group_offset, .006

    def review_last_pair(self, key, report, observation, target, rotation):
        return target

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        action, reached = super().servo(observation, target, rotation, speed, tolerance)
        if (self.control.stage == "TRANSPORT" and self.active is not None
                and self.active.get("joint_path_checked") and not self.active.get("joint_crossing")):
            return self.recover()
        return action, reached


def bind_joint_output(transfer, transport, trace_field):
    """Apply absolute joint targets after the inner Cartesian adapter returns."""
    original = transfer.act

    def act(observation, task=""):
        transport.pending_joint_action = None
        action = original(observation, task)
        joint_action = transport.pending_joint_action
        if joint_action is None:
            return action
        row = transfer.trace[-1]
        row[trace_field] = row["action"]
        row["action"] = joint_action.tolist()
        return joint_action

    transfer.act = act
    return original, act


class SparseSingletonTransport(SparseFirstLaneOrder):
    corrected_transport = None
    corrected_joint_transfer = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None or len(geometry.control.slots) != 10 or self.restore_singleton_servo is None:
            return
        transfer = self.inner
        if transfer.controller is not geometry.control:
            return
        transport = CorrectedSingletonTransport(geometry.control, self.events, self.emit_neural, observation)
        self.corrected_transport = transport
        self.install_joint_transfer(transfer, transport)

    def install_joint_transfer(self, transfer, transport):
        original, _ = bind_joint_output(transfer, transport, "cartesian_hold_before_joint_crossing")
        self.corrected_joint_transfer = transfer, original

    def remove_corrected_transport(self):
        if self.corrected_joint_transfer is not None:
            transfer, original = self.corrected_joint_transfer
            transfer.act = original
            self.corrected_joint_transfer = None
        if self.corrected_transport is not None:
            self.corrected_transport.restore()
            self.corrected_transport = None

    def reset(self, context):
        self.remove_corrected_transport()
        super().reset(context)

    def close(self):
        self.remove_corrected_transport()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseSingletonTransport)
