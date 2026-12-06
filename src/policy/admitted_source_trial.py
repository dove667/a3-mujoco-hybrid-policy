"""Carry a reviewed first-packet slot into guarded source geometry."""

import numpy as np

from borderline_sparse_trial import BorderlineSparseTrial
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from variable_neural_geometry import packet_indices


POSTURE_FLOOR = .97


def install_geometry_admission(helper, recovery, independent, emit):
    control = helper.control
    ids = packet_indices(control)
    slot = recovery["slot"]
    threshold = helper.presence_threshold
    if (len(control.slots) != 10 or control.batch_index != 0 or not ids or slot not in ids
            or len(ids) not in (2, 3, 4) or any(i < 0 or i >= 80 for i in ids)
            or recovery["planner_inclusion_threshold"] != threshold):
        return
    planned = list(ids)
    recorded_presence = recovery["unmodified_presence_probability"]
    if (float(helper.presence[slot]) != recorded_presence
            or not .90 <= recorded_presence < threshold
            or any(helper.presence[i] < threshold for i in ids if i != slot)
            or independent.shape != (80,) or not np.isfinite(independent[planned]).all()
            or min(independent[planned]) < POSTURE_FLOOR
            or min(helper.upright[planned]) < max(POSTURE_FLOOR, helper.upright_threshold)):
        return

    original = helper.eligible

    def eligible(observation, scene):
        if (control.batch_index != 0 or helper.last_prediction_batch != 0
                or packet_indices(control) != ids):
            return original(observation, scene)
        raw = helper.presence
        admitted = np.array(raw, copy=True)
        admitted[slot] = threshold
        helper.presence = admitted
        try:
            decision = original(observation, scene)
        finally:
            helper.presence = raw
        if decision is not None:
            emit({
                "event": "admit_reviewed_source_slot_to_first_geometry",
                "slot": slot,
                "indices": planned,
                "raw_presence": recorded_presence,
                "conditional_min": float(min(helper.upright[planned])),
                "independent_min": float(min(independent[planned])),
            })
        return decision

    helper.eligible = eligible


class AdmittedSourceTrial(BorderlineSparseTrial):
    def start(self, observation):
        super().start(observation)
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None:
            return
        recoveries = [e for e in self.events if e.get("event") == "recover_borderline_public_source_slot"]
        posture = next((e for e in self.events if e.get("event") == "initial_rgb_upright_grid"), None)
        if len(recoveries) == 1 and posture is not None:
            scores = np.asarray(posture["probability"], dtype=float)
            install_geometry_admission(helper, recoveries[0], scores, self.emit_neural)


def make_candidate():
    install_base_geometry_hook()
    return configured(AdmittedSourceTrial)
