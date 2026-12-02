"""Try the existing release lift earlier when the jaw has stopped opening."""

import json
import sys
from collections import deque

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two10_column_anchor import AnchoredInner


class DetectOpeningStall(AnchoredInner):
    def __init__(self, context):
        super().__init__(context)
        self.opening_window = deque(maxlen=6)
        self.assisted_batches = set()

    def act(self, observation, task=""):
        action = super().act(observation, task)
        controller = self.policy.active.controller
        if controller.stage != "OPEN":
            self.opening_window.clear()
            return action

        pads = controller._touch(observation)
        actual = controller.actual_opening
        if (
            controller._release_goal - actual <= 0.012
            or min(pads) >= 0.12
            or max(pads) < 0.55
        ):
            self.opening_window.clear()
            return action
        self.opening_window.append(actual)
        if (
            controller.phase_steps <= 25
            or controller.batch_index in self.assisted_batches
            or len(self.opening_window) != self.opening_window.maxlen
            or np.ptp(self.opening_window) >= 0.002
        ):
            return action

        self.assisted_batches.add(controller.batch_index)
        pose = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        controller.opening = actual
        controller._release_lift = pose + [0.0, 0.0, 0.006]
        controller._event("release_disengage", "stalled opening with sustained unilateral fingertip contact")
        print(json.dumps({
            "event": "release_opening_stall",
            "step": self.trace[-1]["step"],
            "batch": controller.batch_index,
            "opening": float(actual),
            "opening_goal": float(controller._release_goal),
            "pads_n": pads.tolist(),
        }), flush=True)
        controller._advance("RELEASE_LIFT")
        action = controller._hold()
        self.trace[-1].update(phase=controller.stage, action=action.tolist())
        return action


if __name__ == "__main__":
    variant = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    variants = {"baseline": AnchoredInner, "candidate": DetectOpeningStall}
    if variant not in variants:
        raise SystemExit("First argument must be baseline or candidate")
    evaluation.CrossColumnVisual = variants[variant]
    evaluation.main()
