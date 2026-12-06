"""Retry a measured source-gap failure with a separately confirmed unused window."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller
from source_x_bound import grid_group_xy
from variable_neural_geometry import packet_indices


GAP_FAILURE = "fresh measured gap needs source reassociation at a reached high pose"
MIN_FAILURES = 2
MAX_FRESH_CHECKS = 3
MIN_CONFIDENCE = .95
MIN_VIEW_DISTANCE_M = .06


def fresh_gap_windows(geometry, reserved, fresh_presence, fresh_posture, wrist_xy):
    combined = np.minimum.reduce((geometry.presence, fresh_presence, fresh_posture))
    candidates = []
    for group in confirmed_windows(combined, 5, MIN_CONFIDENCE):
        column = group["column"]
        if reserved.intersection(group["indices"]) or column in geometry.blocked_columns:
            continue
        xy = grid_group_xy(geometry.endpoints, column, group["start"], 5, .0088333333333333)
        distance = float(np.linalg.norm(wrist_xy - xy))
        if np.isfinite(distance) and distance >= MIN_VIEW_DISTANCE_M:
            candidates.append(((-float(group["confidence"]), distance, group["indices"][0]), group))
    return candidates


def choose_fresh_window(geometry, reserved, fresh_presence, fresh_posture, wrist_xy):
    candidates = fresh_gap_windows(geometry, reserved, fresh_presence, fresh_posture, wrist_xy)
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


class GapWindowTrial(PlacementLedgerContinuityDiagnostic):
    def choose_gap_replacement(self, geometry, reserved, presence, posture, wrist_xy, source_column):
        return choose_fresh_window(geometry, reserved, presence, posture, wrist_xy)

    def start(self, observation):
        self.gap_replacement_batch = None
        self.gap_checks = {}
        super().start(observation)

    def maybe_refresh_source(self, observation):
        self.maybe_switch_gap_window(observation)
        super().maybe_refresh_source(observation)

    def maybe_switch_gap_window(self, observation):
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is None or geometry.active is not None or self.gap_replacement_batch is not None:
            return
        control = geometry.control
        batch = control.batch_index
        if (control.stage != "SELECT" or control.count != 5 or control.remaining_steps < 300
                or getattr(control, "_source_view_active_packet", None) is not None
                or getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(key) for key in (
                    "held_indices", "taken_indices", "extracted_candidate_indices",
                ))):
            return

        adapter = control.explicit_packet_adapter
        current = packet_indices(control)
        current_source = adapter.operation()["source"]
        if current is None or current != tuple(current_source["indices"]):
            return
        reports = [r for r in control.batch_reports if r.get("batch_index") == batch]
        recent = reports[-MIN_FAILURES:]
        if (len(recent) < MIN_FAILURES
                or len({r.get("attempt") for r in recent}) != MIN_FAILURES
                or any(tuple(r.get("indices", ())) != current or r.get("reason") != GAP_FAILURE
                       for r in recent)
                or any(r.get("grasp_verified") or r.get("count_verified") for r in reports)):
            return

        pads = np.asarray(observation["observation.force"])[12:14]
        wrist = np.asarray(observation["observation.eef_pose"])[:3]
        clearance = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        if (pads.shape != (2,) or wrist.shape != (3,) or not np.isfinite(np.r_[pads, wrist]).all()
                or max(pads) >= .12 or wrist[2] < clearance):
            return

        checked = self.gap_checks.setdefault(batch, set())
        attempt = recent[-1]["attempt"]
        if attempt in checked or len(checked) >= MAX_FRESH_CHECKS:
            return
        checked.add(attempt)
        presence = np.asarray(self.occupancy_reader.read(observation), dtype=float)
        posture = np.asarray(self.conditional_reader.read(observation), dtype=float)
        endpoints = self.occupancy_reader.last_endpoints
        if (presence.shape != (80,) or posture.shape != (80,)
                or not np.isfinite(presence).all() or not np.isfinite(posture).all()
                or not np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6)
                or not np.allclose(endpoints, geometry.endpoints, rtol=0, atol=1e-6)):
            return
        reserved = set(control.completed_indices)
        for operation in adapter.operations:
            reserved.update(operation["source"]["indices"])
        chosen = self.choose_gap_replacement(
            geometry, reserved, presence, posture, wrist[:2], current_source["column"],
        )
        if chosen is None:
            self.emit_neural({"event": "no_fresh_unused_gap_window", "batch": batch,
                              "failed_attempt": attempt})
            return

        adapter.operation()["source"] = chosen
        control.source_column = chosen["column"]
        control.ledger.update(planned_indices=list(chosen["indices"]), state="planned", recovery_indices=[])
        control._source_memory.pop(batch, None)
        control._alignment_geometry = None
        control._source_reassociation_pending = None
        control._e_source_view_required = True
        self.gap_replacement_batch = batch
        self.emit_neural({
            "event": "switch_after_repeated_measured_source_gap",
            "batch": batch,
            "original_indices": list(current),
            "replacement": chosen,
            "fresh_presence_minimum": float(min(presence[chosen["indices"]])),
            "fresh_posture_minimum": float(min(posture[chosen["indices"]])),
            "failed_attempts": [r["attempt"] for r in recent],
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(GapWindowTrial)


class SlowGapPlacementTrial(GapWindowTrial):
    placement_control = None
    slow_only_replaced_gap_batch = False

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        adapter = getattr(control, "explicit_packet_adapter", None)
        if self.variable_branch and adapter is not None and adapter.initial_count == 0:
            self.placement_control = control
            self.native_servo = control._servo
            self.slow_attempts = set()
            control._servo = self.slow_final_descent

    def should_limit_final_descent(self, control):
        return not self.slow_only_replaced_gap_batch or control.batch_index == self.gap_replacement_batch

    def slow_final_descent(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.placement_control
        report = control.current_report or {}
        if (control.stage == "PLACE" and control.count == 5 and speed > .0012
                and self.should_limit_final_descent(control)
                and report.get("count_verified") is True and report.get("attempt") is not None):
            wrist = np.asarray(observation["observation.eef_pose"])[:3]
            error = wrist - np.asarray(target)
            if 0. < error[2] <= .035 and np.linalg.norm(error[:2]) <= .012:
                speed = .0012
                key = control.batch_index, report["attempt"]
                if key not in self.slow_attempts:
                    self.slow_attempts.add(key)
                    self.emit_neural({"event": "limit_verified_gap_placement_descent",
                                      "batch": key[0], "attempt": key[1],
                                      "height_to_goal_m": float(error[2])})
        return self.native_servo(observation, target, rotation, speed, tolerance)

    def restore_placement_servo(self):
        if self.placement_control is not None:
            self.placement_control._servo = self.native_servo
            self.placement_control = None

    def reset(self, context):
        self.restore_placement_servo()
        super().reset(context)

    def close(self):
        self.restore_placement_servo()
        super().close()


def make_slow_placement_candidate():
    install_base_geometry_hook()
    return configured(SlowGapPlacementTrial)
