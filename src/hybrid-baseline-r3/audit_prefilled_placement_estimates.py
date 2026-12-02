"""Record public RGB and robot geometry used to set the prefilled placement goal."""

import json
import os

import numpy as np
import torch

from evaluate_research_hybrid import PrefilledFallback, ResearchHybrid
from fit import LABEL_CENTER, LABEL_SCALE, crop, make_model


class PrefilledPlacementReadout(PrefilledFallback):
    def reset(self, context):
        super().reset(context)
        self.front_model = make_model().eval()
        self.front_model.load_state_dict(torch.load(
            os.environ["A3_TARGET_FRONT_WEIGHTS"], map_location="cpu", weights_only=True,
        ))
        self.initial_y = None
        self.recorded = set()

    @torch.inference_mode()
    def act(self, observation, task=""):
        if self.initial_y is None:
            pixels = crop(observation["observation.images.front"][:, :, ::-1])
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()[None] / 255
            self.initial_y = float(self.front_model(tensor)[0, 1] * LABEL_SCALE[1] + LABEL_CENTER[1])

        action = super().act(observation, task)
        if self.transfer is None:
            return action
        controller = self.transfer.policy.active.controller
        stage = controller.stage
        goal = controller._placement_goal
        if stage not in ("PLACE", "OPEN", "RETRACT") or stage in self.recorded or goal is None:
            return action
        self.recorded.add(stage)
        box = controller._target_box_reference
        offset = controller._held_center_local
        if offset is None:
            offset = controller._group_offset
        position, rotation = goal
        row = np.array([-np.sin(box["yaw"]), np.cos(box["yaw"]), 0.0])
        wrist, measured_rotation = controller._snapshot_pose(observation)
        print(json.dumps({
            "event": "prefilled_placement_estimate", "stage": stage, "step": len(self.transfer.trace),
            "box_center_m": box["center"], "box_yaw": box["yaw"], "box_confidence": box.get("confidence"),
            "box_anchor_confirmed": box.get("anchor_confirmed"), "initial_front_y_m": self.initial_y,
            "held_confidence": controller._held_pose_confidence, "held_offset_m": offset,
            "goal_wrist_m": position, "goal_payload_m": position + rotation @ offset,
            "measured_wrist_m": wrist, "measured_payload_m": wrist + measured_rotation @ offset,
            "estimated_goal_along_box_mm": 1000 * ((position + rotation @ offset - box["center"]) @ row),
        }, default=lambda value: value.tolist()), flush=True)
        return action


class PrefilledPlacementAudit(ResearchHybrid):
    prefilled_type = PrefilledPlacementReadout
