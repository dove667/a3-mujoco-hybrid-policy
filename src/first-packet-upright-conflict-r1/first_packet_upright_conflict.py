"""Resolve strong conflicting posture evidence before the first source descent."""

import numpy as np
from variable_neural_geometry import packet_indices


PRECONTACT_STAGES = frozenset({
    "SELECT", "SOURCE_OBSERVE", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN",
    "XY_COARSE", "ALIGN_OBSERVE", "ALIGN_RETURN",
})


def upright_hypothesis(group, indices, presence, upright):
    reported = group.get("indices") if group else None
    if (reported is None or indices is None or len(indices) != 5
            or tuple(reported) != indices
            or not group.get("tilt_verified") or (group.get("confidence") or 0) < .6
            or not 20 <= (group.get("tilt_deg") or 0) <= 35):
        return None
    selected = list(indices)
    if min(presence[selected]) < .95 or min(upright[selected]) < .99:
        return None
    return {**group, "tilt_verified": False, "tilt_deg": 0.0}


class FirstPacketUprightConflict:
    def __init__(self, controller, geometry, emit):
        self.control = controller
        self.geometry = geometry
        self.emit = emit
        self.original = controller.act
        self.disabled = False
        self.reported = set()
        controller.act = self.act

    def act(self, observation, scene):
        control = self.control
        if not self.disabled:
            pads = np.asarray(observation["observation.force"])[12:14]
            self.disabled = (control.batch_index != 0 or control.stage not in PRECONTACT_STAGES
                             or pads.shape != (2,) or not np.isfinite(pads).all()
                             or max(pads) >= .12)
        if not self.disabled and not control._repairing and control._source_recovery_count == 0:
            indices = packet_indices(control)
            group = scene.get("group")
            proposal = upright_hypothesis(group, indices, self.geometry.presence, self.geometry.upright)
            if proposal is not None:
                if indices not in self.reported:
                    self.reported.add(indices)
                    self.emit({"event": "prefer_public_upright_first_packet",
                               "indices": list(indices), "controller_step": control.total_steps,
                               "raw_tilt_deg": float(group["tilt_deg"]),
                               "minimum_conditional_upright": float(min(self.geometry.upright[list(indices)]))})
                scene = {**scene, "group": proposal}
        return self.original(observation, scene)

    def restore(self):
        self.control.act = self.original
