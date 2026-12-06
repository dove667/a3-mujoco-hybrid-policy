"""Protect the occupied target lane when public held-pose estimates disagree."""

import numpy as np

from final_placement_audit import is_single_box_packet_plan
from public_controller_readout import policy_controller
from controllers.two5_inner.observation_path import PathFeasibility, PublicPathIK


def lateral_correction(goal, rotation, box, half, measurements, *, small_box=False):
    yaw = float(box["yaw"])
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    raw_centers = np.array([item["raw_center_tool"] for item in measurements])
    learned_centers = np.array([item["center_tool"] for item in measurements])
    if (
        raw_centers.shape != (2, 3) or learned_centers.shape != (2, 3)
        or not np.isfinite(raw_centers).all() or not np.isfinite(learned_centers).all()
    ):
        return None
    shifts = (learned_centers - raw_centers) @ rotation.T @ axis
    shift = float(np.mean(shifts))
    intended_x = float(axis @ (goal + rotation @ learned_centers.mean(0) - box["center"]))
    direction = -np.sign(intended_x) if small_box else np.sign(intended_x)
    minimum, maximum = (.0025, .007) if small_box else (.010, .022)
    if np.ptp(shifts) > .003 or abs(intended_x) < .020 or not minimum <= shift * direction <= maximum:
        return None
    raw_rotation = np.asarray(measurements[-1]["raw_rotation_tool"], dtype=float)
    if raw_rotation.shape != (3, 3) or not np.isfinite(raw_rotation).all():
        return None
    radius = float(np.abs(axis @ rotation @ raw_rotation) @ half)
    return axis * shift, intended_x, radius


def explicit_small_box_final(control):
    adapter = getattr(control, "explicit_packet_adapter", None)
    if adapter is None or adapter.initial_count or list(control.batch_sizes) != [5, 5]:
        return False
    targets = {(item["target_index"], item["target_column"]) for item in adapter.operations}
    return targets == {(0, 0), (0, 1)} and control.batch_index == 1


class FinalPayloadAlignment:
    payload_alignment_control = None
    payload_alignment_servo = None
    payload_alignment_reviewed = False
    early_lane_alignment_reviewed = False

    def act(self, observation, task=""):
        control = policy_controller(self)
        if self.payload_alignment_servo is not None and (
            control is not self.payload_alignment_control or control.stage != "PLACE"
        ):
            self.restore_payload_alignment()
        if (control is not None and control.stage == "PLACE" and not control._repairing
                and control._placement_goal is not None):
            if (not self.early_lane_alignment_reviewed and control.batch_index == 1
                    and is_single_box_packet_plan(control)):
                self.review_final_payload(control, observation, early_lane=True)
            elif not self.payload_alignment_reviewed and explicit_small_box_final(control):
                self.review_final_payload(control, observation, small_box=True)
            elif (not self.payload_alignment_reviewed and control.batch_index == 3
                    and is_single_box_packet_plan(control)):
                self.review_final_payload(control, observation)
        return super().act(observation, task)

    def review_final_payload(self, control, observation, *, small_box=False, early_lane=False):
        box = control._target_box_reference or {}
        report = control.current_report or {}
        pads = np.asarray(observation["observation.force"][12:14])
        wrist = np.asarray(observation["observation.eef_pose"][:3])
        clearance = .020 if small_box or early_lane else .075
        required_releases = {0} if small_box or early_lane else {0, 1}
        if (
            not box.get("anchor_confirmed") or box.get("yaw") is None or box.get("center") is None
            or float(box.get("confidence") or 0.) < .80
            or wrist[2] < box["center"][2] + control.geometry.target_bin_wall_height_m + clearance
            or not np.isfinite(np.r_[pads, wrist]).all() or min(pads) < 1. or max(pads) > 2.2
            or not report.get("grasp_verified") or report.get("count_verified") is not True
            or not required_releases.issubset({
                item["batch_index"] for item in control.batch_reports
                if item.get("count_verified") is True and item.get("release_state") == "valid"
            })
        ):
            return
        width = control._held_width
        if width is None or not np.isfinite(width) or width <= 0.:
            return
        measurements = [
            item for item in self.events if item.get("event") == "reference_neural_payload_pose"
            and item.get("batch") == control.batch_index and item.get("stage") == "TRANSPORT"
            and 0 <= control.total_steps - item["step"] <= 65
            and item.get("visibility_gate", 0.) >= .80 and item.get("raw_slip_m") is not None
            and item["raw_slip_m"] <= .003
        ][-2:]
        if len(measurements) != 2 or measurements[0]["measurement_id"] == measurements[1]["measurement_id"]:
            return

        goal, rotation = map(np.asarray, control._placement_goal)
        half = np.asarray(control.half_size).copy()
        half[1] = width / 2
        if early_lane:
            self.early_lane_alignment_reviewed = True
            if not self.payload_clears_rim(control, observation, measurements[-1], half, box):
                return
        else:
            self.payload_alignment_reviewed = True
        result = lateral_correction(goal, rotation, box, half, measurements, small_box=small_box)
        if result is None:
            self.emit_neural({
                "event": "decline_final_payload_lateral_correction",
                "reason": "Public held-pose estimates do not support an inward error of the loaded packet",
            })
            return
        offset, intended_x, radius = result
        if small_box:
            corrected_position = fit_explicit_small_lane(offset, intended_x, radius, box, control.geometry, half[0])
        else:
            corrected_position = fit_target_lane(offset, intended_x, radius, box, control.geometry, half[0])
        if corrected_position is None:
            self.emit_neural({
                "event": "decline_final_payload_lateral_correction",
                "reason": "The public wall and adjacent nominal lane leave no verified clearance",
                "intended_payload_x_m": intended_x, "payload_half_extent_x_m": radius,
            })
            return
        offset, placed_x = corrected_position
        corrected = goal + offset
        hover = wrist + offset
        check = PathFeasibility(control.config)
        ik = PublicPathIK(check.model, control.config)
        nodes = [
            dict(name=name, position=position, rotation=rotation, opening=control.actual_opening,
                 carrying=True, box_key="target_box")
            for name, position in (("lateral_hover", hover), ("corrected_target_descent", corrected))
        ]
        reach = ik.check_ik_path(observation, nodes, position_tolerance_m=.0025, rotation_tolerance_rad=.07)
        if reach["state"] != "reachable":
            self.emit_neural({"event": "decline_final_payload_lateral_correction", "reach": reach["state"]})
            return
        control._placement_goal = (corrected, rotation)
        report["placement_goal_position"] = corrected.tolist()
        self.payload_alignment_control = control
        self.payload_alignment_servo = control._servo
        self.payload_alignment_hover = hover
        control._servo = self.servo_lateral_hover
        event = "correct_early_payload_lateral_position" if early_lane else "correct_final_payload_lateral_position"
        self.emit_neural({
            "event": event, "batch": control.batch_index,
            "explicit_small_box": small_box,
            "world_offset_m": offset.tolist(),
            "measurements": [item["measurement_id"] for item in measurements],
            "intended_payload_x_m": intended_x, "corrected_payload_x_m": placed_x,
            "payload_half_extent_x_m": radius,
        })

    @staticmethod
    def payload_clears_rim(control, observation, raw_measurement, half, box):
        position, rotation = control._snapshot_pose(observation)
        center = np.asarray(raw_measurement["raw_center_tool"], dtype=float)
        orientation = np.asarray(raw_measurement["raw_rotation_tool"], dtype=float)
        if (center.shape != (3,) or orientation.shape != (3, 3)
                or not np.isfinite(center).all() or not np.isfinite(orientation).all()):
            return False
        bottom = (position + rotation @ center)[2] - np.abs((rotation @ orientation)[2]) @ half
        rim = box["center"][2] + control.geometry.target_bin_wall_height_m
        return bottom >= rim + .006

    def servo_lateral_hover(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.payload_alignment_control
        if control.stage != "PLACE":
            servo = self.payload_alignment_servo
            self.restore_payload_alignment()
            return servo(observation, target, rotation, speed, tolerance)
        action, reached = self.payload_alignment_servo(
            observation, self.payload_alignment_hover, rotation, .003, .001,
        )
        if reached:
            self.restore_payload_alignment()
            control._waypoint_reached()
        return action, False

    def restore_payload_alignment(self):
        if self.payload_alignment_servo is not None:
            self.payload_alignment_control._servo = self.payload_alignment_servo
            self.payload_alignment_servo = None
            self.payload_alignment_control = None

    def reset(self, context):
        self.restore_payload_alignment()
        self.payload_alignment_reviewed = False
        self.early_lane_alignment_reviewed = False
        super().reset(context)

    def close(self):
        self.restore_payload_alignment()
        super().close()


def fit_explicit_small_lane(offset, intended_x, radius, box, geometry, adjacent_radius):
    camera_fit = box.get("pose_diagnostics", {}).get("left_wrist", {})
    if not camera_fit.get("metric_observable") or not camera_fit.get("complete_metric_outline"):
        return None
    center = np.asarray(camera_fit.get("center"), dtype=float)
    uncertainty = float(camera_fit.get("uncertainty_m") or 0.)
    if center.shape != (3,) or not np.isfinite(center).all() or not .001 <= uncertainty <= .004:
        return None
    yaw = float(box["yaw"])
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    disagreement = abs(float(axis @ (center - box["center"])))
    if disagreement > .002 or abs(float(camera_fit.get("yaw") or 0.) - yaw) > .06:
        return None
    opposite = [abs(slot[0]) for slot in geometry.target_slots_local_m if slot[0] * intended_x < 0.]
    if not opposite:
        return None
    maximum_x = geometry.target_bin_half_size_m[0] - geometry.bin_wall_thickness_m
    maximum_x -= radius + uncertainty + disagreement + .0002
    minimum_x = radius + adjacent_radius + .003 - min(opposite)
    if maximum_x < minimum_x:
        return None
    placed_x = float(np.clip(abs(intended_x), minimum_x, maximum_x))
    shift = np.linalg.norm(offset) + abs(intended_x) - placed_x
    if not .002 <= shift <= .007:
        return None
    return -np.sign(intended_x) * shift * axis, placed_x


def fit_target_lane(offset, intended_x, radius, box, geometry, adjacent_radius):
    """Keep the corrected payload between the wall and the nominal occupied lane."""
    direction = np.sign(intended_x)
    opposite = [abs(slot[0]) for slot in geometry.target_slots_local_m if slot[0] * direction < 0.]
    if not opposite:
        return None
    required_x = radius + adjacent_radius + .001 - min(opposite)
    inner_half = geometry.target_bin_half_size_m[0] - geometry.bin_wall_thickness_m
    maximum_x = inner_half - radius - float(box.get("position_error_m") or 0.) - .0004
    placed_x = min(abs(intended_x), maximum_x)
    shift = np.linalg.norm(offset)
    reduction = abs(intended_x) - placed_x
    if placed_x < required_x or shift - reduction < .006:
        return None
    return offset * (1. - reduction / shift), direction * placed_x
