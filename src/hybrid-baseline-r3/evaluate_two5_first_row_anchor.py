"""Use the unobstructed front view for a bounded first-placement row correction."""

import json
import os

import numpy as np
import torch

from evaluate_cross_column_snapshot import CrossColumnSnapshot
from evaluate_two5_source_column_guard import GuardedSourceColumn
from fit import LABEL_CENTER, LABEL_SCALE, crop, make_model


class FirstRowAnchor(CrossColumnSnapshot):
    def reset(self, context):
        super().reset(context)
        self.initial_y = None
        self.adjusted_goal = None
        if isinstance(self.controller, GuardedSourceColumn):
            self.target_model = make_model().eval()
            self.target_model.load_state_dict(torch.load(
                os.environ["A3_TARGET_FRONT_WEIGHTS"], map_location="cpu", weights_only=True,
            ))

    @torch.inference_mode()
    def act(self, observation, task=""):
        if not isinstance(self.controller, GuardedSourceColumn):
            return super().act(observation, task)
        if self.initial_y is None:
            pixels = crop(observation["observation.images.front"][:, :, ::-1])
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()[None] / 255
            normalized_y = float(self.target_model(tensor)[0, 1])
            self.initial_y = normalized_y * float(LABEL_SCALE[1]) + float(LABEL_CENTER[1])

        controller = self.controller.policy.active.controller
        if controller.batch_index == 0 and controller.stage == "PLACE" and controller._placement_goal is not None:
            goal, _ = controller._placement_goal
            if goal is not self.adjusted_goal:
                self.adjusted_goal = goal
                box = controller._target_box_reference
                delta_y = self.initial_y - float(box["center"][1])
                row = np.array([-np.sin(box["yaw"]), np.cos(box["yaw"]), 0.0])
                if not box.get("anchor_confirmed") and 0.003 <= abs(delta_y) <= 0.010 and row[1] > 0.95:
                    goal[:] += row * delta_y / row[1]
                    print(json.dumps({
                        "event": "first_placement_row_anchor", "step": len(self.controller.trace),
                        "shift_mm": 1000 * delta_y / row[1],
                    }), flush=True)
        return super().act(observation, task)
