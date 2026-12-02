"""Resolve a lone borderline occupied slot for the existing remaining-slot planner."""

from copy import deepcopy

import nonempty_target_policy_r2 as nonempty
import numpy as np
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control

__all__ = ["make_candidate", "make_control"]

OCCUPIED = .95
EMPTY = .05
BORDERLINE_OCCUPIED = .94


def confirmed_slot(scene, local_scores):
    if (local_scores is None or scene["instance_count"] != 1
            or len(scene["instances"]) != 1 or scene["count_probability"] < OCCUPIED):
        return None
    box = scene["instances"][0]
    if (box["desired_count_prediction"] != 10 or box["desired_count_probability"] < OCCUPIED
            or box.get("geometry_status") != "pale_instance_refined"):
        return None
    scores = np.asarray(box["occupied_slot_probabilities"][:10])
    if not np.array_equal(scores, local_scores):
        return None
    occupied_or_unknown = np.flatnonzero(scores > EMPTY)
    if len(occupied_or_unknown) != 1:
        return None
    index = int(occupied_or_unknown[0])
    return index if BORDERLINE_OCCUPIED <= scores[index] < OCCUPIED else None


class BorderlinePrefillDiagnostic(RegisteredPostureDiagnostic):
    def slot_probabilities(self, image, center, yaw):
        probabilities = super().slot_probabilities(image, center, yaw)
        self.local_target_slot_scores = probabilities.copy()
        return probabilities

    def start(self, observation):
        self.local_target_slot_scores = None
        original = nonempty.plan_nonempty_target

        def plan(control, presence, scene):
            operations, count, reason = original(control, presence, scene)
            if reason != "target_slots_unresolved":
                return operations, count, reason
            index = confirmed_slot(scene, self.local_target_slot_scores)
            if index is None:
                return operations, count, reason

            temporary = deepcopy(scene)
            scores = temporary["instances"][0]["occupied_slot_probabilities"]
            measurement = scores[index]
            scores[index] = OCCUPIED
            retry = original(control, presence, temporary)
            packets, inferred_count, _ = retry
            if packets is None:
                return operations, count, reason
            self.emit_neural({
                "event": "resolve_borderline_prefilled_slot",
                "slot": index,
                "public_occupancy_probability": measurement,
                "initial_occupied_count": inferred_count,
                "packet_counts": [packet["count"] for packet in packets],
            })
            return retry

        nonempty.plan_nonempty_target = plan
        try:
            super().start(observation)
        finally:
            nonempty.plan_nonempty_target = original


def make_candidate():
    install_base_geometry_hook()
    return configured(BorderlinePrefillDiagnostic)
