"""Enable the frozen public RGB payload estimator for explicit variable packets."""

import numpy as np
from reference_neural_held_pose import NeuralHeldPose


class NominalNeuralPayload(NeuralHeldPose):
    def estimate_scene(self, scene, observation, request):
        result = super().estimate_scene(scene, observation, request)
        if result is scene:
            return scene
        held = result["held"]
        center = np.asarray(held["center_tool"])
        rotation = np.asarray(held["rotation_tool"])
        cad = np.asarray(self.actor.controller.half_size)
        half = np.array([cad[0], float(held["width_m"]) / 2, cad[2]])
        corners = np.array([[x, y, z]
                            for x in (-half[0], half[0])
                            for y in (-half[1], half[1])
                            for z in (-half[2], half[2])]) @ rotation.T + center
        return {**result, "held": {
            **held,
            "bounds_tool": np.column_stack((corners.min(0), corners.max(0))),
            "nominal_cookie_cad": cad.tolist(),
        }}
