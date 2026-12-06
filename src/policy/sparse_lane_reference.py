"""Resolve a corroborated lateral disagreement before placing a sparse packet."""

from collections import deque

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from sparse_opening_pair_probe import SparseOpeningPairProbe


def corroborated_lateral_shift(initial, reference, front, wrist):
    if (
        not front.get("valid") or float(front.get("confidence") or 0.) < .60
        or float(front.get("visible_fraction") or 0.) < .80
        or not wrist.get("valid") or float(wrist.get("visible_fraction", 1.)) >= .65
        or reference.get("pose_camera") != "left_wrist"
    ):
        return None
    center = np.asarray(reference.get("center"), dtype=float)
    front_center = np.asarray(front.get("center"), dtype=float)
    yaw = float(reference.get("yaw", np.nan))
    if (
        center.shape != (3,) or front_center.shape != (3,) or initial.shape != (2,)
        or not np.isfinite(np.r_[center, front_center, initial, yaw]).all()
    ):
        return None
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    initial_shift = float(axis[:2] @ (initial - center[:2]))
    front_shift = float(axis @ (front_center - center))
    if not .008 <= initial_shift <= .022 or abs(front_shift - initial_shift) > .005:
        return None
    return center, yaw, axis, min(initial_shift, .012), front_shift


class SparseLaneReference(SparseOpeningPairProbe):
    initial_rim_xy = None
    lateral_anchor = None
    corrected_batches = None
    lateral_approach = None
    lateral_servo = None

    def reset(self, context):
        self.restore_lateral_servo()
        self.initial_rim_xy = None
        self.lateral_anchor = None
        self.corrected_batches = None
        super().reset(context)

    def start(self, observation):
        self.initial_rim_xy = None
        self.lateral_anchor = None
        self.corrected_batches = set()
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None or len(helper.control.slots) != 20:
            return
        adapter = helper.control.explicit_packet_adapter
        if adapter.initial_count or np.count_nonzero(helper.presence >= .95) != 20:
            return
        packet_counts = [row["count"] for row in adapter.operations]
        if sum(packet_counts) != 20 or not any(count < 5 for count in packet_counts):
            return
        scene = next((row["refined"] for row in self.events
                      if row.get("event") == "initial_public_target_scene"), {})
        if scene.get("instance_count") != 1 or scene.get("count_probability", 0.) < .95:
            return
        instance, = scene["instances"]
        occupancy = np.asarray(instance["occupied_slot_probabilities"], dtype=float)
        center = np.asarray(instance["center_xy_m"], dtype=float)
        if (
            occupancy.shape == (20,) and np.isfinite(occupancy).all() and np.max(occupancy) <= .05
            and center.shape == (2,) and np.isfinite(center).all()
        ):
            self.initial_rim_xy = center
            self.install_lateral_servo(helper.control)

    def act(self, observation, task=""):
        if self.initial_rim_xy is not None:
            self.review_lateral_reference(observation)
        return super().act(observation, task)

    def review_lateral_reference(self, observation):
        control = policy_controller(self)
        if (
            control is None or control.stage != "PLACE" or control.phase_steps > 1
            or control.batch_index in self.corrected_batches
            or control._repairing or control._placement_goal is None
        ):
            return
        report = control.current_report or {}
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            not bool(report.get("grasp_verified")) or not bool(report.get("count_verified"))
            or pads.shape != (2,) or not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 4.
            or observation.get("safety_stop")
        ):
            return
        local = np.asarray(control._expected_local_center, dtype=float)
        if local.shape != (3,) or not np.isfinite(local).all() or abs(local[0]) < .015:
            return

        reference = control._target_box_reference or {}
        if reference.get("anchor_confirmed") is not True:
            return
        diagnostics = reference.get("pose_diagnostics") or {}
        front, wrist = diagnostics.get("front") or {}, diagnostics.get("left_wrist") or {}
        if front.get("valid"):
            self.lateral_anchor = corroborated_lateral_shift(self.initial_rim_xy, reference, front, wrist)
        anchor = self.lateral_anchor
        if anchor is None or reference.get("pose_camera") != "left_wrist":
            return

        frozen_center, yaw, axis, shift, front_shift = anchor
        current = np.asarray(reference.get("center"), dtype=float)
        current_yaw = float(reference.get("yaw", np.nan))
        if (
            current.shape != (3,) or not np.allclose(current, frozen_center, rtol=0., atol=.002)
            or not np.isfinite(current_yaw) or abs(current_yaw - yaw) > .02
            or np.sign(local[0]) * (local[0] + shift) < .012
        ):
            return

        position, rotation = control._placement_goal
        target = np.asarray(position) + shift * axis
        control._expected_local_center = local + [shift, 0., 0.]
        control._placement_goal = target, rotation
        report["placement_goal_position"] = target.tolist()
        self.corrected_batches.add(control.batch_index)
        wrist, wrist_rotation = control._snapshot_pose(observation)
        rim = current[2] + control.geometry.target_bin_wall_height_m
        height = max(float(wrist[2]) + .006, rim + .035)
        self.lateral_approach = {
            "batch": control.batch_index, "step": control.total_steps,
            "waypoints": deque([
                (np.r_[wrist[:2], height], wrist_rotation.copy()),
                (np.r_[target[:2], height], np.asarray(rotation).copy()),
            ]),
        }
        self.emit_neural({
            "event": "corroborate_sparse_lateral_box_reference", "batch": control.batch_index,
            "lateral_shift_m": shift, "front_minus_wrist_lateral_m": front_shift,
            "target_lane": int(control.explicit_packet_adapter.operation()["target_column"]),
            "front_currently_valid": bool(front.get("valid")),
        })

    def install_lateral_servo(self, control):
        native = control._servo

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            approach = self.lateral_approach
            if approach is None:
                return native(observation, target, rotation, speed, tolerance)
            if control.stage != "PLACE" or control.batch_index != approach["batch"]:
                self.lateral_approach = None
                return native(observation, target, rotation, speed, tolerance)
            pads = np.asarray(observation["observation.force"])[12:14]
            if (
                pads.shape != (2,) or not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 4.
                or observation.get("safety_stop") or control.total_steps - approach["step"] > 36
            ):
                self.lateral_approach = None
                control._b2_begin("corroborated sparse box approach lost contact or pose progress")
                return control._hold(), False
            waypoint, orientation = approach["waypoints"][0]
            action, reached = native(observation, waypoint, orientation, .004, .001)
            if reached:
                approach["waypoints"].popleft()
                control._waypoint_reached()
                if not approach["waypoints"]:
                    self.lateral_approach = None
                    self.emit_neural({
                        "event": "complete_sparse_lateral_approach_above_rim", "batch": control.batch_index,
                        "staging_steps": control.total_steps - approach["step"],
                    })
            return action, False

        control._servo = servo
        self.lateral_servo = control, native, servo

    def restore_lateral_servo(self):
        self.lateral_approach = None
        if self.lateral_servo is not None:
            control, native, servo = self.lateral_servo
            if control._servo is not servo:
                raise RuntimeError("Another component replaced the sparse lateral approach")
            control._servo = native
            self.lateral_servo = None

    def close(self):
        self.restore_lateral_servo()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseLaneReference)
