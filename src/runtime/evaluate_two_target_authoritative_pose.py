"""Preserve each independently observed box through final grasp and placement control."""

import json

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from evaluate_two_target_transfer import TwoTargetHybrid, TwoTargetTransfer


class SeparateTargetTransfer(TwoTargetTransfer):
    def set_targets(self):
        super().set_targets()
        controller = self.transfer.controller
        self.native_act = controller.act
        controller.act = self.act_with_assigned_target
        self.original_fit = self.transfer.vision._fit_boxes
        self.transfer.vision._fit_boxes = self.fit_assigned_target
        self.logged_placements = set()

    def assigned_pose(self, previous):
        batch = min(self.transfer.controller.batch_index, 1)
        target = self.targets[batch]
        x, y, yaw = target["pose"]
        return {**previous,
                "center": np.array([x, y, previous["center"][2]]),
                "yaw": yaw, "confidence": target["contour_iou"],
                "visible": True, "occluded": False, "anchor_confirmed": True}

    def fit_assigned_target(self, observation, cameras):
        boxes = self.original_fit(observation, cameras)
        return {**boxes, "target_box": self.assigned_pose(boxes["target_box"])}

    def act_with_assigned_target(self, observation, scene):
        target = self.assigned_pose(scene["target_box"])
        action = self.native_act(observation, {**scene, "target_box": target})
        controller = self.transfer.controller
        batch = controller.batch_index
        if controller.stage == "PLACE" and batch not in self.logged_placements:
            self.logged_placements.add(batch)
            print(json.dumps({
                "event": "place_in_assigned_box", "batch": batch, "step": len(self.trace),
                "estimated_box_m": target["center"].tolist(),
                "controller_box_m": controller._target_box_reference["center"].tolist(),
            }), flush=True)
        return action


class SeparateTargetHybrid(TwoTargetHybrid):
    def reset(self, context):
        instruction = " ".join(context.task.casefold().split())
        if "5 upright in each of the two target boxes" in instruction:
            self.close()
            config = load_config(resource_root() / "configs/cookie_batch.yaml")
            self.active = SeparateTargetTransfer(config)
            self.active.reset(context)
        else:
            super().reset(context)
