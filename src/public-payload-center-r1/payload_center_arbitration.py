"""Use a reliable observed packet center for placement while retaining learned posture."""

import numpy as np
from variable_neural_payload import NominalNeuralPayload


def select_public_center(control, held, learned):
    adapter = getattr(control, "explicit_packet_adapter", None)
    slots = np.asarray(control.slots)
    columns, sizes = np.unique(slots[:, 0], return_counts=True)
    confidence = np.asarray([float(held.get("pose_confidence") or 0),
                             float(held.get("count_confidence") or 0)])
    if (adapter is None or adapter.initial_count != 0 or len(columns) != 2
            or not np.array_equal(sizes, [5, 5]) or control.count != 5
            or held.get("count") != 5 or not np.isfinite(confidence).all()
            or float(held.get("pose_confidence") or 0) < .85
            or float(held.get("count_confidence") or 0) < .65
            or not 0 <= float(held.get("age_steps", 99)) <= 4):
        return None
    raw = np.asarray(held.get("center_tool"), dtype=float)
    if (raw.shape != (3,) or not np.isfinite(raw).all()
            or np.linalg.norm(raw) > .1 or np.linalg.norm(raw - learned) > .006):
        return None
    return raw.copy()


class PublicCenterPayload(NominalNeuralPayload):
    def estimate_scene(self, scene, observation, request):
        result = super().estimate_scene(scene, observation, request)
        if result is scene:
            return result
        held = result["held"]
        center = select_public_center(
            self.actor.controller, scene["held"], np.asarray(held["center_tool"]))
        if center is None:
            return result
        return {**result, "held": {
            **held, "placement_center_tool": center,
            "placement_center_measurement_id": scene["held"].get("measurement_id"),
        }}


class PlacementCenterScope:
    """Correct the placement tool target; retain the original slip-state estimator."""

    def __init__(self, control, emit):
        self.control, self.emit = control, emit
        self.original = control._place_pose
        self.wrapper = self.place_pose
        self.installed = True
        self.seen = set()
        control._place_pose = self.wrapper

    def place_pose(self, scene, clearance=0.0):
        position, rotation = self.original(scene, clearance)
        control = self.control
        raw = (scene.get("held") or {}).get("placement_center_tool")
        learned = control._held_center_local
        if raw is None or learned is None:
            return position, rotation
        delta = np.asarray(raw) - np.asarray(learned)
        corrected = np.asarray(position) - np.asarray(rotation) @ delta
        key = (control.batch_index, tuple(np.round(delta, 6)))
        if key not in self.seen:
            self.seen.add(key)
            event = {
                "event": "use_public_payload_placement_center",
                "motor": control.total_steps, "batch": control.batch_index,
                "raw_center_tool": np.asarray(raw).tolist(),
                "cached_learned_center_tool": np.asarray(learned).tolist(),
                "world_tool_target_delta_m": (corrected - position).tolist(),
                "scope": "Confident complete-five packet,initially empty small target",
            }
            self.emit(event)
            if control.current_report is not None:
                control.current_report["placement_center_arbitration"] = event
        return corrected, rotation

    def restore(self):
        if not self.installed:
            return
        if self.control._place_pose is not self.wrapper:
            raise ValueError("Another component replaced the placement center hook")
        self.control._place_pose = self.original
        self.installed = False
