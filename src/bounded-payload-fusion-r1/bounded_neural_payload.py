"""Fuse only the measured packet-broad component under a committed public gate."""
import numpy as np
from bounded_payload_gate import BoundedPayloadGate
from variable_neural_payload import NominalNeuralPayload


class BoundedNeuralPayload(NominalNeuralPayload):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.center_gate = BoundedPayloadGate()
        self.last_bias_event = None

    def estimate_scene(self, scene, observation, request):
        result = super().estimate_scene(scene, observation, request)
        control = self.actor.controller
        if (result is scene or len(control.slots) != 20 or control.count != 5):
            return result
        raw, held = scene["held"], result["held"]
        center = np.asarray(held["center_tool"])
        geometric = np.asarray(raw["center_tool"])
        rotation = np.asarray(held["rotation_tool"])
        axis = rotation[:, 0] / np.linalg.norm(rotation[:, 0])
        delta = float((geometric - center) @ axis)
        key = (control.batch_index, self.reference.generation)
        bias = self.center_gate.observe(key, held["measurement_id"], request.get("stage"),
                                        float(raw.get("pose_confidence") or 0), delta)
        if bias is None:
            return result
        revised_center = center + axis * bias
        cad = np.asarray(control.half_size)
        half = [cad[0], float(held["width_m"]) / 2, cad[2]]
        corners = np.array([[x, y, z] for x in (-half[0], half[0])
                            for y in (-half[1], half[1]) for z in (-half[2], half[2])])
        corners = corners @ rotation.T + revised_center
        event_key = (key, held["measurement_id"])
        if event_key != self.last_bias_event:
            self.last_bias_event = event_key
            self.emit({"event": "bounded_payload_center_correction",
                       "batch": control.batch_index, "controller_step": control.total_steps,
                       "stage": request.get("stage"), "bias_m": bias,
                       "learned_center_tool": center.tolist(),
                       "used_center_tool": revised_center.tolist(),
                       "current_broad_disagreement_m": delta,
                       "rule": "3distinct stable visibility>=.85,2to6mm disagreement;median bias capped4mm,held for grasp generation"})
        revised = {**held, "center_tool": revised_center,
                   "bounds_tool": np.column_stack((corners.min(0), corners.max(0))),
                   "bounded_center_bias_m": bias}
        # Existing neural orientation, slip, count and bilateral-grip checks remain active.
        return {**result, "held": revised}
