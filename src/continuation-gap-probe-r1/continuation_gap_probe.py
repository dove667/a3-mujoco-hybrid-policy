"""Use repeated public alignment evidence for one slow continuation descent."""

from collections import deque
from math import isfinite

import numpy as np


DESCENT_SPEED_M = 0.0012
RETREAT_FORCE_N = 4.0
CLEAR_HAND_FORCE_N = 0.12
MIN_BROAD_JUMP_M = 0.008
MAX_POSE_DRIFT_M = 0.003
MAX_EVIDENCE_AGE = 6
OPENING_STROKE_M = 0.085


def within(value, low, high):
    return value is not None and isfinite(value) and low <= value <= high


def trusted_measurement(local):
    """Identify an informative but narrowly uncertain local gap."""
    gap = local.get("gap_width_m")
    error = local.get("relative_error_m")
    uncertainty = local.get("uncertainty_m")
    measurement = local.get("measurement_id")
    return (
        measurement is not None
        and local.get("state") == "correct"
        and local.get("cache_state") != "fresh_gap_not_insertable"
        and within(local.get("confidence"), 0.75, 1)
        and within(gap, 0.0025, 0.0035)
        and within(error, 0, 0.0013)
        and within(local.get("broad_error_m"), -0.001, 0.001)
        and within(local.get("opening_error_m"), 0, 0.0008)
        and within(uncertainty, 0, 0.0011)
        and (gap - 0.001) / 2 + 0.00015 >= uncertainty
        and within(local.get("recommended_opening"), 0, 1)
    )


def supported_probe(recent, current, position, opening, motor):
    if len(recent) < 2 or current.get("cache_state") != "fresh_gap_not_insertable":
        return None
    if not within(abs(current.get("broad_error_m", 0) or 0), MIN_BROAD_JUMP_M, 0.03):
        return None
    first, last = recent[-2], recent[-1]
    if first["id"] == last["id"] or any(
        not 0 <= motor - item["step"] <= MAX_EVIDENCE_AGE
        or np.linalg.norm(item["position"] - position) > MAX_POSE_DRIFT_M
        for item in (first, last)
    ):
        return None
    if abs(first["gap"] - last["gap"]) > 0.0004:
        return None
    if not within(abs(opening - last["opening"]) * OPENING_STROKE_M, 0, 0.0008):
        return None
    return last


class ContinuationGapProbe:
    def __init__(self, controller, emit):
        self.control = controller
        self.emit = emit
        self.original_act = controller.act
        self.original_alignment_now = controller._alignment_now
        self.original_request = controller._request_alignment_observation
        self.original_servo = controller._servo
        self.recent = deque(maxlen=2)
        self.scope = None
        self.used = False
        self.armed_batch = None
        controller.act = self.act
        controller._alignment_now = self.alignment_now
        controller._request_alignment_observation = self.request
        controller._servo = self.servo

    def alignment_now(self, observation, scene):
        control = self.control
        report = control.current_report or {}
        scope = (control.batch_index, report.get("attempt"), tuple(report.get("indices", ())))
        if self.scope != scope:
            self.recent.clear()
            self.scope = scope
        local = self.original_alignment_now(observation, scene)
        if trusted_measurement(local):
            identifier = local["measurement_id"]
            if not self.recent or identifier != self.recent[-1]["id"]:
                self.recent.append({
                    "id": identifier, "step": control.total_steps,
                    "position": np.asarray(observation["observation.eef_pose"][:3]).copy(),
                    "gap": local["gap_width_m"], "opening": local["recommended_opening"],
                })
        return local

    def request(self, observation, scene):
        control = self.control
        if (self.used or control.batch_index < 1 or control.count != 5
                or control.current_report is None or control._alignment_attempt_views < 2
                or control.remaining_steps < 300 or getattr(control, "_carrying_recovery", False)
                or control._repairing or not control._source_path
                or any(control.ledger.get(key) for key in (
                    "held_indices", "taken_indices", "extracted_candidate_indices",
                ))
                or not any(report["batch_index"] < control.batch_index
                           and report.get("grasp_verified") is True
                           and report.get("release_state") == "valid"
                           for report in control.batch_reports)
                or max(control._touch(observation)) >= CLEAR_HAND_FORCE_N):
            return self.original_request(observation, scene)
        position, rotation = control._snapshot_pose(observation)
        if not within(position[2] - control._pick[2], 0.02, 0.04):
            return self.original_request(observation, scene)
        supported = supported_probe(self.recent, scene.get("local_align") or {}, position,
                                    control.actual_opening, control.total_steps)
        if supported is None:
            return self.original_request(observation, scene)

        self.used = True
        self.armed_batch = control.batch_index
        control._pick[:2] = position[:2]
        control._pick_rotation = rotation
        control.opening = supported["opening"]
        control.current_report.update(alignment_verified=False,
                                      alignment_mode="bounded_public_continuation_probe")
        control._advance("DESCEND")
        self.emit({
            "event": "start_bounded_continuation_descent",
            "batch": self.armed_batch, "controller_step": control.total_steps,
            "source_indices": list(control.current_report["indices"]),
            "support_ids": [str(reading["id"]) for reading in self.recent],
            "supported_gap_m": supported["gap"],
        })

    def probing(self):
        return self.armed_batch == self.control.batch_index and self.control.stage == "DESCEND"

    def servo(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        if self.probing():
            speed = min(speed, DESCENT_SPEED_M)
        return self.original_servo(observation, target, rotation, speed, tolerance)

    def act(self, observation, scene):
        control = self.control
        if self.probing() and max(control._touch(observation)) >= RETREAT_FORCE_N:
            position, rotation = control._snapshot_pose(observation)
            control._obs = observation
            control.actual_opening = float(observation["observation.state"][7])
            control._start_source_recovery("early contact during bounded continuation descent")
            control._recovery_waypoints = [(position + np.array([0., 0., .025]), rotation)]
            self.emit({"event": "retreat_bounded_continuation_descent",
                       "batch": self.armed_batch, "controller_step": control.total_steps})
        action = self.original_act(observation, scene)
        if self.armed_batch is not None and not self.probing():
            self.armed_batch = None
        return action

    def restore(self):
        control = self.control
        control.act = self.original_act
        control._alignment_now = self.original_alignment_now
        control._request_alignment_observation = self.original_request
        control._servo = self.original_servo
