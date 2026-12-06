"""Resolve an unreachable terminal singleton descent with a small pose correction."""

import numpy as np
from scipy.spatial.transform import Rotation

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from sparse_target_lane_assignment import SparseTargetLaneAssignment
from variable_neural_geometry import packet_indices
from controllers.two5_source1.e_source_view import SourceViewPlanner


PREINSERT_CLEARANCE_M = .024
PICK_TOLERANCE_M = .0013


def descent_waypoints(pick, rotation):
    return [
        {"name": "singleton_preinsert", "position": pick + [0., 0., PREINSERT_CLEARANCE_M], "rotation": rotation},
        {"name": "singleton_pick", "position": pick, "rotation": rotation},
    ]


def choose_reachable_descent(ik, observation, pick, rotation, *, approach=None):
    """Search along the jaw length while preserving the nominal closing coordinate."""
    if approach is None:
        nominal = ik.check_ik_path(
            observation, descent_waypoints(pick, rotation),
            position_tolerance_m=PICK_TOLERANCE_M, rotation_tolerance_rad=.07,
        )
        if nominal["state"] != "unreachable":
            return None
    closing = rotation[:2, 0]
    length = np.linalg.norm(closing)
    if not np.isfinite(length) or length < .95:
        return None
    closing_axis = np.r_[closing / length, 0.]
    long_axis = np.array([-closing_axis[1], closing_axis[0], 0.])
    for degrees in (0., 1., -1., 2., -2.):
        turn = Rotation.from_rotvec(np.deg2rad(degrees) * closing_axis).as_matrix()
        revised_rotation = turn @ rotation
        for millimeters in (0., -1., 1., -2., 2., -3., 3.):
            if degrees == 0. and millimeters == 0.:
                continue
            revised_pick = pick + (.001 * millimeters) * long_axis
            waypoints = descent_waypoints(revised_pick, revised_rotation)
            if approach is not None:
                waypoints.insert(0, {
                    "name": "source_approach",
                    "position": approach + revised_pick - pick,
                    "rotation": revised_rotation,
                })
            result = ik.check_ik_path(
                observation, waypoints,
                position_tolerance_m=PICK_TOLERANCE_M, rotation_tolerance_rad=.04,
            )
            if result["state"] == "reachable":
                return revised_pick, revised_rotation, millimeters, degrees, result
    return None


def install_pick_pose(control, goal, rotation):
    """Move the tool trajectory while keeping the same world-space cookie hypothesis."""
    shift = goal - control._pick
    world_center = control._pick + control._pick_rotation @ control._group_offset
    world_rotation = control._pick_rotation @ control._held_cookie_local
    control._pick = goal
    control._pick_rotation = rotation
    control._high = control._high + shift
    control._preinsert = control._preinsert + shift
    control._trial = control._trial + shift
    control._group_offset = rotation.T @ (world_center - goal)
    control._held_cookie_local = rotation.T @ world_rotation


class SparseSingletonDescent(SparseTargetLaneAssignment):
    restore_singleton_servo = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        bridge = getattr(self, "source_view_bridge", None)
        if geometry is None or bridge is None or bridge.control is not geometry.control:
            return
        control = geometry.control
        operations = control.explicit_packet_adapter.operations
        if (len(control.slots) != 20 or operations[-1]["count"] != 1
                or sum(op["count"] for op in operations) != 20):
            return
        self.install_source_descent(geometry, bridge, {len(operations) - 1})

    def install_source_descent(self, geometry, bridge, batches, *, count=1, neural_alignment_only=False):
        control = geometry.control
        native = control._servo
        tested_attempts = set()
        pending_hover = None
        attempt_key = None

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal pending_hover, attempt_key
            slots = packet_indices(control)
            report = control.current_report or {}
            batch = control.batch_index
            key = (batch, slots, report.get("attempt"))
            if (control.stage != "DESCEND" or batch not in batches
                    or target is not control._pick or slots is None or len(slots) != count
                    or getattr(control, "_carrying_recovery", False)):
                pending_hover = None
                return native(observation, target, rotation, speed, tolerance)
            if (neural_alignment_only and report.get("alignment_mode")
                    != "public_neural_pose_then_measured_force_width_trial"):
                return native(observation, target, rotation, speed, tolerance)
            if pending_hover is not None and key != attempt_key:
                pending_hover = None
            pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
            empty = (pads.shape == (2,) and np.isfinite(pads).all() and max(pads) < .12
                     and not any(control.ledger.get(field) for field in (
                         "held_indices", "taken_indices", "extracted_candidate_indices",
                     )))
            if pending_hover is None and key not in tested_attempts and empty and control.phase_steps <= 2:
                tested_attempts.add(key)
                confirmed = min(geometry.presence[list(slots)]) >= .95
                posture = min(geometry.upright[list(slots)])
                if count == 2:
                    confirmed = confirmed and geometry.last_prediction_batch == batch and posture >= .98
                if confirmed and posture >= .95:
                    planner = bridge.planner or SourceViewPlanner(bridge.vision)
                    solution = choose_reachable_descent(planner.ik, observation, target, rotation)
                    if count == 2:
                        self.emit_neural({
                            "event": "review_terminal_sparse_pair_descent", "batch": batch,
                            "slots": list(slots), "corrected_path_found": solution is not None,
                        })
                    if solution is not None:
                        pick, corrected_rotation, offset, angle, certificate = solution
                        install_pick_pose(control, pick, corrected_rotation)
                        pending_hover = control._preinsert.copy()
                        attempt_key = key
                        event = ("correct_unreachable_neural_singleton_descent" if neural_alignment_only
                                 else "correct_unreachable_terminal_singleton_descent")
                        if count == 2:
                            event = "correct_unreachable_terminal_pair_descent"
                        self.emit_neural({
                            "event": event, "batch": batch, "slots": list(slots), "attempt": report.get("attempt"),
                            "jaw_length_offset_mm": offset, "closing_axis_rotation_deg": angle,
                            "max_predicted_position_error_m": certificate["max_position_error_m"],
                        })
            if pending_hover is not None:
                if not empty:
                    pending_hover = None
                    reason = ("contact during corrected singleton preinsert" if count == 1
                              else "contact during corrected pair preinsert")
                    control._start_source_recovery(reason, carrying=False)
                    return control._hold(), False
                action, reached = native(observation, pending_hover, control._pick_rotation, speed, PICK_TOLERANCE_M)
                if reached:
                    pending_hover = None
                    control._waypoint_reached()
                return action, False
            return native(observation, control._pick, control._pick_rotation, speed, tolerance)

        control._servo = servo

        def restore():
            if control._servo is not servo:
                raise RuntimeError("Unexpected singleton descent servo replacement")
            control._servo = native

        self.restore_singleton_servo = restore

    def remove_singleton_descent(self):
        if self.restore_singleton_servo is not None:
            self.restore_singleton_servo()
            self.restore_singleton_servo = None

    def reset(self, context):
        self.remove_singleton_descent()
        super().reset(context)

    def close(self):
        self.remove_singleton_descent()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseSingletonDescent)
