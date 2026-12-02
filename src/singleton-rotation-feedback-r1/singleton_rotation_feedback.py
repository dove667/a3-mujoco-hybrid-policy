"""Retain neural payload centers while using measured geometry for singleton angles."""

import numpy as np
from scipy.spatial.transform import Rotation
from variable_neural_payload import NominalNeuralPayload


class SingletonRotationPayload(NominalNeuralPayload):
    def estimate_scene(self, scene, observation, request):
        result = super().estimate_scene(scene, observation, request)
        if result is scene or (scene.get("held") or {}).get("count") != 1:
            return result
        raw_rotation = np.asarray(scene["held"]["rotation_tool"], dtype=float)
        if (raw_rotation.shape != (3, 3) or not np.isfinite(raw_rotation).all()
            or not np.allclose(raw_rotation.T @ raw_rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(raw_rotation), 1, atol=1e-5)):
            return result
        held = result["held"]
        key = (self.actor.controller.batch_index, self.reference.generation)
        if getattr(self, "singleton_rotation_key", None) != key:
            self.singleton_rotation_key = key
            self.singleton_rotation_anchor = raw_rotation.copy()
        slip_angle = float(Rotation.from_matrix(
            self.singleton_rotation_anchor.T @ raw_rotation
        ).magnitude())
        half = np.array([self.actor.controller.half_size[0], held["width_m"] / 2,
                         self.actor.controller.half_size[2]])
        center = np.asarray(held["center_tool"])
        corners = np.array([[x, y, z]
                            for x in (-half[0], half[0])
                            for y in (-half[1], half[1])
                            for z in (-half[2], half[2])]) @ raw_rotation.T + center
        self.emit({
            "event": "select_public_singleton_rotation",
            "batch": self.actor.controller.batch_index,
            "neural_center_tool": center.tolist(),
            "neural_rotation_tool": np.asarray(held["rotation_tool"]).tolist(),
            "selected_rotation_tool": raw_rotation.tolist(),
            "selected_slip_rad": slip_angle,
            "input_contract": "Public high-confidence singleton geometry,neural center,own reference",
        })
        return {**result, "held": {
            **held, "rotation_tool": raw_rotation, "slip_rad": slip_angle,
            "bounds_tool": np.column_stack((corners.min(0), corners.max(0))),
            "geometry_method": "neural_center_singleton_geometric_rotation",
        }}
