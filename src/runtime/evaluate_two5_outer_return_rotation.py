"""Reduce wrist rotation on the empty high return to avoid position drift."""

import json

import numpy as np

from evaluate_two5_outer_lateral_transit import OuterLateralTransit


class BoundedReturnRotation:
    def __init__(self, controller):
        self.controller = controller
        self.servo = controller._servo
        self.logged = False

    def __call__(self, observation, target, rotation, *args, **kwargs):
        action, reached = self.servo(observation, target, rotation, *args, **kwargs)
        controller = self.controller
        if (
            controller.stage != "SOURCE_OBSERVE" or controller.batch_index != 1
            or min(float(observation["observation.eef_pose"][2]), float(target[2])) < 0.800
            or max(controller._touch(observation)) >= 0.12
        ):
            return action, reached
        increment = float(np.linalg.norm(action[3:6]))
        limit = min(0.025, controller.rotation_scale) / controller.rotation_scale
        if increment > limit:
            action[3:6] *= limit / increment
            if not self.logged:
                self.logged = True
                print(json.dumps({"event": "bound_empty_return_rotation",
                                  "step": controller.total_steps, "limit_rad": 0.025}), flush=True)
        return action, reached


class OuterReturnRotation(OuterLateralTransit):
    def reset(self, context):
        super().reset(context)
        if self.view_search is not None:
            controller = self.view_search.controller
            controller._servo = BoundedReturnRotation(controller)
