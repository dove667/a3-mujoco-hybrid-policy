"""Recover one borderline public source slot when the usual planner has no complete plan."""

import numpy as np

import variable_fill_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control


PRESENT = .95
ABSENT = .05
BORDERLINE_MIN = .90


def propose(probability, scene):
    """Return one source slot supported by its score and a strong same-column neighbor."""
    probability = np.asarray(probability)
    if (probability.shape != (80,) or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Expected eighty finite public source probabilities")
    if (scene["instance_count"] != 1 or len(scene["instances"]) != 1
            or scene["count_probability"] < PRESENT):
        return None
    target = scene["instances"][0]
    capacity = target["desired_count_prediction"]
    if (capacity not in (10, 20) or target["desired_count_probability"] < PRESENT
            or any(value > ABSENT for value in target["occupied_slot_probabilities"][:capacity])):
        return None
    strong = probability >= PRESENT
    borderline = np.flatnonzero((probability > ABSENT) & ~strong)
    if strong.sum() != capacity - 1 or len(borderline) != 1:
        return None
    index = int(borderline[0])
    neighbors = [i for i in (index - 1, index + 1)
                 if 0 <= i < 80 and i // 20 == index // 20]
    if probability[index] < BORDERLINE_MIN or not any(strong[i] for i in neighbors):
        return None
    return index


def choose_with_rescue(choose, control, probability, scene, emit):
    operations, reason = choose(control, probability, scene)
    if operations is not None or reason != "no_complete_variable_plan":
        return operations, reason
    index = propose(probability, scene)
    if index is None:
        return operations, reason
    alternate = np.asarray(probability, dtype=float).copy()
    original_score = alternate[index]
    alternate[index] = PRESENT
    revised, revised_reason = choose(control, alternate, scene)
    if revised is None:
        return operations, reason
    emit({
        "event": "recover_borderline_public_source_slot", "slot": index,
        "unmodified_presence_probability": float(original_score),
        "planner_inclusion_threshold": PRESENT,
        "packet_counts": [packet["count"] for packet in revised],
    })
    return revised, revised_reason


class BorderlineInventoryDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        original = variable_fill_policy.choose_variable_operations

        def choose(control, probability, scene):
            return choose_with_rescue(original, control, probability, scene, self.emit_neural)

        variable_fill_policy.choose_variable_operations = choose
        try:
            super().start(observation)
        finally:
            variable_fill_policy.choose_variable_operations = original


def make_candidate():
    install_base_geometry_hook()
    return configured(BorderlineInventoryDiagnostic)
