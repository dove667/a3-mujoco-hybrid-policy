"""Carry bounded startup inventory evidence into the first guarded source approach."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_borderline_policy import RegisteredBorderlineDiagnostic
from registered_borderline_policy import make_candidate as make_control
from variable_neural_geometry import packet_indices


MIN_PACKET_UPRIGHT = 0.99


def install_rescued_first_packet(helper, recovery, emit):
    """Reuse the existing one-probe guards and preserve raw occupancy scores."""
    control = helper.control
    slot = recovery["slot"]
    ids = packet_indices(control)
    threshold = helper.presence_threshold
    if (len(control.slots) != 10 or control.batch_index != 0 or ids is None or slot not in ids
            or recovery["unmodified_presence_probability"] != float(helper.presence[slot])
            or not 0.90 <= helper.presence[slot] < threshold
            or recovery["planner_inclusion_threshold"] != threshold
            or min(helper.upright[list(ids)]) < MIN_PACKET_UPRIGHT
            or any(helper.presence[index] < threshold for index in ids if index != slot)):
        return False

    original_eligible = helper.eligible

    def eligible(observation, scene):
        if (control.batch_index != 0 or helper.last_prediction_batch != 0
                or packet_indices(control) != ids):
            return original_eligible(observation, scene)
        raw = helper.presence
        admitted = np.array(raw, copy=True)
        admitted[slot] = threshold
        helper.presence = admitted
        try:
            result = original_eligible(observation, scene)
        finally:
            helper.presence = raw
        if result is not None:
            emit({
                "event": "use_rescued_inventory_for_first_guarded_geometry",
                "slot": slot,
                "indices": list(ids),
                "presence_probability": float(raw[slot]),
                "minimum_posture_probability": float(min(helper.upright[list(ids)])),
                "controller_step": control.total_steps,
            })
        return result

    helper.eligible = eligible
    return True


class RescuedSourceGeometryDiagnostic(RegisteredBorderlineDiagnostic):
    def start(self, observation):
        super().start(observation)
        helper = getattr(self, "variable_geometry_helper", None)
        recoveries = [event for event in self.events
                      if event.get("event") == "recover_borderline_public_source_slot"]
        if helper is not None and len(recoveries) == 1:
            install_rescued_first_packet(helper, recoveries[0], self.emit_neural)


def make_candidate():
    install_base_geometry_hook()
    return configured(RescuedSourceGeometryDiagnostic)
