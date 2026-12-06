"""Keep the second outer-column load high until it reaches the target."""

import json

import numpy as np

from evaluate_two5_refit_outer_return import RefitOuterReturnHybrid
from instruction_policy import resolve_instruction


class HighLoadedTraverse:
    def __init__(self, controller):
        self.control = controller
        self.original_servo = controller._servo
        self.attempt = None
        self.completed = False
        self.raise_goal = None
        self.traverse_goal = None
        self.heading = None

    def __call__(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        control = self.control
        if control.stage != "TRANSPORT" or control.batch_index != 1 or control._repairing:
            return self.original_servo(observation, target, rotation, speed, tolerance)

        attempt = control.ledger["attempts"]
        if attempt != self.attempt:
            self.attempt = attempt
            self.completed = False
            self.raise_goal = None
            self.traverse_goal = None
        if self.completed:
            return self.original_servo(observation, target, rotation, speed, tolerance)

        pads = control._touch(observation)
        if not 0.8 <= min(pads) <= max(pads) <= 2.2:
            if self.raise_goal is None and self.traverse_goal is None:
                return self.original_servo(observation, target, rotation, speed, tolerance)
            self.completed = True
            control._start_source_recovery("grip changed during raised outer traverse", carrying=True)
            return control._hold(), False

        if self.raise_goal is None and self.traverse_goal is None:
            wrist, self.heading = control._snapshot_pose(observation)
            height = max(float(wrist[2]) + 0.045, float(target[2]) + 0.035)
            self.raise_goal = np.array([wrist[0], wrist[1], height])
            self.traverse_goal = np.array([target[0], target[1], height])
            print(json.dumps({"event": "outer_high_loaded_traverse", "step": control.total_steps,
                              "raise_goal_m": self.raise_goal.tolist(),
                              "traverse_goal_m": self.traverse_goal.tolist()}), flush=True)

        goal = self.raise_goal if self.raise_goal is not None else self.traverse_goal
        action, reached = self.original_servo(observation, goal, self.heading, 0.006, tolerance)
        if reached:
            control._metric = None
            control._last_progress = control.total_steps
            if self.raise_goal is not None:
                self.raise_goal = None
            else:
                self.completed = True
        return action, False


class OuterHighTraverseHybrid(RefitOuterReturnHybrid):
    def reset(self, context):
        super().reset(context)
        task, column, _ = resolve_instruction(context.task)
        if task != "2x5" or column != 4:
            return
        view_search = getattr(self, "view_search", None)
        if view_search is None:
            view_search = getattr(getattr(self.controller, "policy", None), "active", None)
        controller = getattr(view_search, "controller", None)
        if controller is not None:
            controller._servo = HighLoadedTraverse(controller)
