"""Use the existing pose feasibility check on a corroborated final source pair."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_target_pose_policy import NominalVision
from sparse_descend_escape_limited_policy import escape_decision, public_occupancy
from sparse_pair_front_alignment import fit_pair_along_row
from sparse_pair_joint_approach import SparsePairJointApproach, plan_pair_joint_approach
from sparse_residual_inventory import SparseInitialLongitudinal
from sparse_singleton_descent import choose_reachable_descent, install_pick_pose
from sparse_singleton_transport import CertifiedSparseTransport, bind_joint_output
from variable_neural_geometry import packet_indices
from controllers.two5_source1.e_source_view import SourceViewPlanner
from controllers.two5_source1.geometry.rule_controller import PAD_OFFSET


def choose_pair_pitch(planner, control, observation, source_axis, source_box, alignment_shift):
    """Rotate about the closing axis, using the inboard half of the visible face if needed."""
    pick, rotation = control._pick, control._pick_rotation
    grip = pick + rotation @ PAD_OFFSET + alignment_shift
    slides = (0., .006, .008, .010, .012)
    for slide, degrees in product(slides, (6., -6., 9., -9., 12., -12., 15., -15.)):
        if slide > control.half_size[0] / 2:
            continue
        turn = Rotation.from_rotvec(np.deg2rad(degrees) * rotation[:, 0]).as_matrix()
        corrected_rotation = turn @ rotation
        corrected = grip + slide * source_axis - corrected_rotation @ PAD_OFFSET
        shift = corrected - pick
        waypoints = [
            dict(name=name, position=position + shift, rotation=corrected_rotation)
            for name, position in (
                ("source_high", control._high),
                ("source_preinsert", control._preinsert + [0., 0., .010]),
                ("source_pick", pick),
            )
        ]
        waypoints[0]["position"] -= alignment_shift
        fit = certify_source_grasp_path(planner, observation, waypoints, source_box)
        if fit is not None:
            approach = plan_pair_joint_approach(planner, control, observation, waypoints[0], source_box)
            if approach is not None:
                return corrected, corrected_rotation, 1000 * slide, degrees, {
                    **fit, "joint_approach": approach, "approach_point": waypoints[0]["position"],
                }
    return None


def certify_source_grasp_path(planner, observation, waypoints, source_box):
    reachable = planner.ik.check_ik_path(
        observation, waypoints, position_tolerance_m=.0013, rotation_tolerance_rad=.04,
    )
    if reachable["state"] != "reachable" or reachable["max_sample_joint_delta_rad"] > .35:
        return None
    source = {"source_box": source_box, "path_scope": "empty_hand_observation"}
    opening = float(observation["observation.state"][7])
    actual = [{**point, "opening": opening, "carrying": False, "box_key": "source_box"}
              for point in planner.ik.last_fk_path]
    path = planner.checker.check_path(observation, actual, None, source, protected_objects=[])
    separation = min((item["minimum_separation_m"] for item in path["segments"]
                      if item["minimum_separation_m"] is not None), default=0.)
    if path["state"] != "feasible" or separation < .003:
        return None
    return {**reachable, "minimum_cad_separation_m": separation}


def unoccupied_pair_neighbors(geometry, slots):
    column, first = divmod(slots[0], 20)
    last = slots[-1] % 20
    nearby = [
        index for index in range(len(geometry.presence))
        if index not in slots and abs(index // 20 - column) <= 1
        and first - 6 <= index % 20 <= last + 6
    ]
    return bool(np.all(geometry.presence[nearby] < .05))


def front_grid_source_box(geometry):
    """Register the source rim center from the retained public column endpoints."""
    control = geometry.control
    measured = np.asarray(geometry.endpoints, dtype=float).reshape(2, 2)
    nominal_slots = np.asarray(control.geometry.cookie_source_positions_m, dtype=float)
    nominal = nominal_slots[[0, 60], :2]
    width = measured[1] - measured[0]
    nominal_width = nominal[1] - nominal[0]
    if not np.isfinite(measured).all() or abs(np.linalg.norm(width) - np.linalg.norm(nominal_width)) > .012:
        return None
    yaw = float(np.arctan2(width[1], width[0]) - np.arctan2(nominal_width[1], nominal_width[0]))
    rotation = Rotation.from_rotvec([0., 0., yaw]).as_matrix()[:2, :2]
    center_offset = np.asarray(control.geometry.source_bin_center_m) - nominal.mean(axis=0)
    center = measured.mean(axis=0) + rotation @ center_offset
    live = (control._scene or {}).get("source_box") or {}
    original = np.asarray(live.get("center"), dtype=float)
    if (original.shape != (3,) or not np.isfinite(original).all()
            or np.linalg.norm(original[:2] - center) > .040 or abs(yaw) > .10):
        return None
    return {"center": [*center, float(original[2])], "yaw": yaw}


class TerminalSparsePairDescent(SparseInitialLongitudinal):
    terminal_pair_descent_installed = False
    sparse_pair_joint_approach = None
    certified_sparse_transport = None

    def start(self, observation):
        self.reviewed_small_pair_approaches = set()
        self.corrected_small_pair_attempts = set()
        self.certified_pair_attempt = None
        self.pair_probe_used = False
        self.pair_front_images = []
        self.prior_pair_front_images = []
        self.nominal_pair_vision = None
        super().start(observation)
        geometry = self.variable_geometry_helper
        bridge = getattr(self, "source_view_bridge", None)
        if geometry is None or bridge is None or bridge.control is not geometry.control:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        operations = adapter.operations
        if (
            len(control.slots) == 20 and not adapter.initial_count
            and operations[-1]["count"] == 2
            and sum(operation["count"] for operation in operations) == 20
        ):
            self.install_source_descent(geometry, bridge, {len(operations) - 1}, count=2)
            self.terminal_pair_descent_installed = True

    def act(self, observation, task=""):
        if self.sparse_pair_joint_approach is not None:
            if self.sparse_pair_joint_approach.control.stage != "APPROACH":
                self.restore_pair_joint_approach()
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            control = geometry.control
            self.update_certified_sparse_transport(control, observation)
            adapter = control.explicit_packet_adapter
            pair_plan = len(control.slots) == 10 and not adapter.initial_count and adapter.operations[-1]["count"] == 2
            final_pair = pair_plan and control.batch_index == len(adapter.operations) - 1
            if (pair_plan and control.batch_index == len(adapter.operations) - 2
                    and control.stage in ("TRANSPORT", "PLACE", "RETRACT")):
                wrist = np.asarray(observation["observation.eef_pose"][:3])
                if abs(wrist[1] - control.geometry.source_bin_center_m[1]) >= .12:
                    source = adapter.operations[-1].get("source") or {}
                    self.capture_pair_front(self.prior_pair_front_images, tuple(source.get("indices", ())),
                                            control, observation)
            if final_pair and control.stage == "APPROACH":
                if self.sparse_pair_joint_approach is None and max(control._touch(observation)) < .12:
                    self.capture_pair_front(self.pair_front_images, packet_indices(control), control, observation)
            if (
                final_pair and control.stage == "APPROACH" and control.phase_steps >= 16
                and control.total_steps - control._last_progress >= 10
            ):
                self.review_small_pair_approach(geometry, observation)
            elif control.stage == "LOCAL_ALIGN" and self.certified_pair_attempt is not None:
                self.probe_certified_pair(geometry, observation)
        return super().act(observation, task)

    def update_certified_sparse_transport(self, control, observation):
        active = self.certified_sparse_transport
        report = control.current_report or {}
        key = control.batch_index, report.get("attempt")
        if active is not None:
            transport, *_ = active
            transport_stages = {"TRANSPORT", "PLACE", *transport.PAUSE_STAGES}
            if key == transport.attempt_key and control.stage in transport_stages:
                return
            self.restore_certified_sparse_transport()
        if (control.stage != "TRANSPORT" or report.get("quantity_verified") is not True
                or self.inner.controller is not control):
            return
        count = report.get("observed_held_count")
        if count == 2 and self.certified_pair_attempt is not None and key == self.certified_pair_attempt[0]:
            self.register_pair_transport_center(control, self.certified_pair_attempt[1])
            action_field = "cartesian_hold_before_pair_crossing"
        elif count == 3 and key == getattr(self, "certified_triple_attempt", None):
            action_field = "cartesian_hold_before_triple_crossing"
        else:
            return
        transport = CertifiedSparseTransport(control, self.events, self.emit_neural, observation, key, count)
        wrapped_servo = control._servo
        original, wrapper = bind_joint_output(self.inner, transport, action_field)
        self.certified_sparse_transport = transport, wrapped_servo, self.inner, original, wrapper

    def register_pair_transport_center(self, control, slots):
        """Use the corroborated source column for placement when held pose is occluded."""
        if control._held_center_local is not None:
            return
        endpoints = np.asarray(self.variable_geometry_helper.endpoints).reshape(2, 2)
        left, right = endpoints
        cross = right - left
        length = np.linalg.norm(cross)
        if not np.isfinite(length) or length <= .10:
            return
        axis = cross / length
        column = slots[0] // 20
        source_center = left + cross * (column / 3)
        nominal_center = control._pick + control._pick_rotation @ control._group_offset
        correction = float(axis @ (source_center - nominal_center[:2]))
        if not .003 <= abs(correction) <= .022:
            return
        delta = np.r_[axis * correction, 0.]
        control._group_offset = control._group_offset + control._pick_rotation.T @ delta
        control._placement_goal = None
        self.emit_neural({
            "event": "register_sparse_pair_placement_center_from_front_grid",
            "batch": control.batch_index, "slots": list(slots), "world_correction_m": delta.tolist(),
        })

    @staticmethod
    def capture_pair_front(samples, slots, control, observation):
        image = observation.get("observation.images.front")
        if not slots or len(slots) != 2 or image is None:
            return
        if samples and control.total_steps - samples[-1][0] < 10:
            return
        samples.append((control.total_steps, slots, np.asarray(image).copy()))
        del samples[:-3]

    def pair_front_alignment(self, vision, geometry, observation, slots, source_box):
        control = geometry.control
        images = [image for step, identity, image in self.pair_front_images
                  if identity == slots and control.total_steps - step <= 55]
        if not images:
            return np.zeros(3)
        recent_count = len(images)
        images.extend(image for _, identity, image in self.prior_pair_front_images if identity == slots)
        if len(images) < 2:
            return np.zeros(3)
        camera = vision._robot_cameras(observation)["front"]
        half = np.asarray(control.half_size, dtype=float).copy()
        layout = np.asarray(control.geometry.cookie_source_positions_m, dtype=float)
        half[1] += np.linalg.norm(layout[1, :2] - layout[0, :2]) / 2
        center = np.asarray(control._selected_center, dtype=float).copy()
        center[2] = control.geometry.cookie_model_z_m
        left, right = np.asarray(geometry.endpoints).reshape(2, 2)
        axis = (right - left) / np.linalg.norm(right - left)
        column_center = left + ((slots[0] // 20) / 3) * (right - left)
        across_error = float(axis @ (column_center - center[:2]))
        if abs(across_error) > .025:
            return np.zeros(3)
        center[:2] += across_error * axis
        shift = fit_pair_along_row(vision, camera, images, recent_count, center, half, source_box["yaw"])
        if shift is None:
            if self.nominal_pair_vision is None:
                self.nominal_pair_vision = NominalVision(control.config)
            shift = fit_pair_along_row(self.nominal_pair_vision, camera, images, recent_count,
                                       center, half, source_box["yaw"])
        return np.zeros(3) if shift is None else shift

    def review_small_pair_approach(self, geometry, observation):
        control = geometry.control
        slots = packet_indices(control)
        attempt = (control.current_report or {}).get("attempt")
        if slots is None or len(slots) != 2 or attempt is None:
            return
        attempt_key = control.batch_index, attempt
        if attempt_key in self.corrected_small_pair_attempts:
            return
        recent = [
            row for row in control.batch_reports if row.get("batch_index") == control.batch_index
            and tuple(row.get("indices") or ()) == slots
        ][-2:]
        if len(recent) != 2 or any(
            row.get("reason") != "approach stopped making pose progress" or row.get("grasp_verified")
            for row in recent
        ):
            return
        pads = np.asarray(observation["observation.force"][12:14])
        wrist = np.asarray(observation["observation.eef_pose"][:3])
        posture = geometry.upright[list(slots)]
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        if (
            not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12 or wrist[2] < rim + .014
            or min(geometry.presence[list(slots)]) < .95 or min(posture) < .80 or max(posture) < .98
            or getattr(control, "_carrying_recovery", False) or observation.get("safety_stop")
        ):
            return
        bridge = getattr(self, "source_view_bridge", None)
        if bridge is None or bridge.control is not control:
            return
        key = slots, tuple(np.round(control._pick / .002).astype(int))
        if key in self.reviewed_small_pair_approaches:
            return
        self.reviewed_small_pair_approaches.add(key)
        planner = bridge.planner or SourceViewPlanner(bridge.vision)
        outer = control.source_column in (1, 4)
        nearby_clear = unoccupied_pair_neighbors(geometry, slots)
        solution, source_box = None, None
        alignment_shift = np.zeros(3)
        if outer and nearby_clear:
            source_box = front_grid_source_box(geometry)
            source_axis = np.r_[geometry.endpoints[2:] - geometry.endpoints[:2], 0.]
            length = np.linalg.norm(source_axis)
            if source_box is not None and np.isfinite(length) and length > .10:
                source_axis *= (1 if control.source_column == 1 else -1) / length
                if abs(source_axis @ control._pick_rotation[:, 0]) <= .10:
                    alignment_shift = self.pair_front_alignment(bridge.vision, geometry, observation, slots, source_box)
                    solution = choose_pair_pitch(planner, control, observation, source_axis, source_box, alignment_shift)
                    if solution is None and np.any(alignment_shift):
                        alignment_shift = np.zeros(3)
                        solution = choose_pair_pitch(planner, control, observation, source_axis, source_box, alignment_shift)
        elif not outer:
            solution = choose_reachable_descent(
                planner.ik, observation, control._pick, control._pick_rotation, approach=control._high,
            )
        self.emit_neural({
            "event": "review_stalled_small_terminal_pair_approach",
            "batch": control.batch_index, "attempt": attempt, "slots": list(slots),
            "upright_probabilities": posture.tolist(), "reachable_path": solution is not None,
            "nearby_source_slots_clear": nearby_clear,
        })
        if solution is None:
            return
        goal, rotation, offset, angle, fit = solution
        install_pick_pose(control, goal, rotation)
        self.corrected_small_pair_attempts.add(attempt_key)
        if source_box is not None:
            control._high = fit["approach_point"]
            self.certified_pair_attempt = attempt_key, slots, goal.copy(), rotation.copy(), planner, source_box
            self.sparse_pair_joint_approach = SparsePairJointApproach(
                control, self.inner, observation, fit["joint_approach"], self.emit_neural,
            )
        control._waypoint_reached()
        self.emit_neural({
            "event": "correct_stalled_small_terminal_pair_approach",
            "batch": control.batch_index, "attempt": attempt, "slots": list(slots),
            "jaw_length_offset_mm": offset, "closing_axis_rotation_deg": angle,
            "max_predicted_position_error_m": fit["max_position_error_m"],
            "front_source_box": source_box,
            "front_along_row_shift_m": alignment_shift.tolist(),
            "minimum_cad_separation_m": fit.get("minimum_cad_separation_m"),
            "joint_waypoints": len(fit.get("joint_approach", ())),
        })

    def probe_certified_pair(self, geometry, observation):
        control = geometry.control
        key, slots, goal, rotation, planner, box = self.certified_pair_attempt
        report = control.current_report or {}
        if (
            self.pair_probe_used or (control.batch_index, report.get("attempt")) != key
            or packet_indices(control) != slots or control.phase_steps < 5
            or observation.get("safety_stop") or np.linalg.norm(control._pick - goal) > .001
            or np.linalg.norm(control._pick_rotation - rotation) > .035
        ):
            return
        scene = control._scene or {}
        local = scene.get("local_align") or {}
        if local.get("valid") or local.get("cache_state") == "fresh_gap_not_insertable":
            return
        evidence = escape_decision(control, scene, control._touch(observation), public_occupancy(self.events))
        if evidence is None:
            return
        wrist, _ = control._snapshot_pose(observation)
        if np.linalg.norm(wrist - (control._preinsert + [0., 0., .010])) > .004:
            return
        self.pair_probe_used = True
        fit = certify_source_grasp_path(planner, observation, [dict(position=goal, rotation=rotation)], box)
        if fit is None:
            return
        report.update(alignment_verified=False, alignment_mode="certified_public_pair_force_probe")
        control._advance("DESCEND")
        self.emit_neural({
            "event": "probe_certified_outer_sparse_pair", "batch": control.batch_index,
            "attempt": key[1], "group_confidence": evidence["group_confidence"],
            "minimum_cad_separation_m": fit["minimum_cad_separation_m"],
        })

    def restore_terminal_pair_descent(self):
        self.restore_certified_sparse_transport()
        self.restore_pair_joint_approach()
        if self.terminal_pair_descent_installed:
            self.remove_singleton_descent()
            self.terminal_pair_descent_installed = False

    def restore_pair_joint_approach(self):
        if self.sparse_pair_joint_approach is not None:
            self.sparse_pair_joint_approach.restore()
            self.sparse_pair_joint_approach = None

    def restore_certified_sparse_transport(self):
        if self.certified_sparse_transport is not None:
            transport, servo, transfer, original, wrapper = self.certified_sparse_transport
            if transfer.act is wrapper:
                transfer.act = original
            if transport.control._servo is servo:
                transport.restore()
            self.certified_sparse_transport = None

    def reset(self, context):
        self.restore_terminal_pair_descent()
        super().reset(context)

    def close(self):
        self.restore_terminal_pair_descent()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalSparsePairDescent)
