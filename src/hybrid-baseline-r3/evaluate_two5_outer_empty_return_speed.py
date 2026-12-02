"""Increase translation speed on the first high, empty return leg."""

import json

from evaluate_two5_outer_return_rotation import OuterReturnRotation


class EmptyReturnSpeed:
    def __init__(self, controller):
        self.controller = controller
        self.servo = controller._servo
        self.completed = False
        self.logged = False

    def __call__(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        controller = self.controller
        first_return = (
            not self.completed and controller.batch_index == 1
            and controller.stage == "SOURCE_OBSERVE"
        )
        if not first_return:
            return self.servo(observation, target, rotation, speed, tolerance)

        high = min(float(observation["observation.eef_pose"][2]), float(target[2])) >= 0.800
        if high and max(controller._touch(observation)) < 0.12:
            speed = max(speed, 0.008)
            if not self.logged:
                self.logged = True
                print(json.dumps({"event": "faster_empty_return", "step": controller.total_steps,
                                  "speed_m": speed}), flush=True)
        action, reached = self.servo(observation, target, rotation, speed, tolerance)
        self.completed = reached
        return action, reached


class FasterEmptyReturnHybrid(OuterReturnRotation):
    def reset(self, context):
        super().reset(context)
        if self.view_search is not None:
            controller = self.view_search.controller
            controller._servo = EmptyReturnSpeed(controller)
