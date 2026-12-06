"""Resolve a single plausible prefilled slot using the public target model."""

import math

import nonempty_target_policy_r2 as nonempty_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic


def single_uncertain_slot(scene):
    if scene["instance_count"] != 1 or scene["count_probability"] < .95:
        return None
    instance, = scene["instances"]
    if instance["desired_count_prediction"] != 10 or instance["desired_count_probability"] < .95:
        return None
    scores = instance["occupied_slot_probabilities"]
    if len(scores) != 20 or not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
        return None
    candidates = [i for i, score in enumerate(scores[:10]) if score > .05]
    if len(candidates) == 1 and .90 <= scores[candidates[0]] < .95:
        return candidates[0]
    return None


class SingletonPrefillTrial(PlacementLedgerContinuityDiagnostic):
    def start(self, observation):
        plan = nonempty_policy.plan_nonempty_target

        def plan_with_singleton(control, presence, scene):
            slot = single_uncertain_slot(scene)
            if slot is None:
                return plan(control, presence, scene)
            instance, = scene["instances"]
            occupancy = list(instance["occupied_slot_probabilities"])
            before = float(occupancy[slot])
            occupancy[slot] = .95
            adjusted = {**scene, "instances": [{**instance, "occupied_slot_probabilities": occupancy}]}
            operations, count, reason = plan(control, presence, adjusted)
            self.emit_neural({
                "event": "resolve_public_singleton_prefill", "slot": slot, "raw_probability": before,
                "accepted": operations is not None, "initial_count": count, "reason": reason,
            })
            return operations, count, reason

        nonempty_policy.plan_nonempty_target = plan_with_singleton
        try:
            super().start(observation)
        finally:
            nonempty_policy.plan_nonempty_target = plan


def make_candidate():
    install_base_geometry_hook()
    return configured(SingletonPrefillTrial)
