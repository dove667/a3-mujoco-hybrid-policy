"""Apply a 4 mm inward adjustment on the first placement after active selection."""

import json

import numpy as np

import evaluate_planned_source_windows as evaluation


class FirstPlacementInset(evaluation.PlannedSourceWindows):
    def reset(self, context):
        super().reset(context)
        self.previous_goal = None

    def transfer_step(self, observation, task):
        controller = self.transfer.controller
        goal = controller._placement_goal
        if (
            controller.stage == "PLACE" and controller.batch_index == 0
            and goal is not None and goal is not self.previous_goal
            and controller._target_box_reference is not None
        ):
            position, rotation = goal
            yaw = float(controller._target_box_reference.get("yaw", 0.0))
            shift = 0.004 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            controller._placement_goal = (position + shift, rotation)
            self.previous_goal = controller._placement_goal
            print(json.dumps({"event": "first_placement_inset", "step": len(self.trace), "shift_m": shift.tolist()}),
                  flush=True)
        return super().transfer_step(observation, task)


if __name__ == "__main__":
    evaluation.PlannedSourceWindows = FirstPlacementInset
    evaluation.main()
