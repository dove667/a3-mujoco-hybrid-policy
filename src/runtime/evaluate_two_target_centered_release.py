"""Place the second five-cookie batch toward its own empty box center."""

import json

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from evaluate_two_target_authoritative_pose import SeparateTargetHybrid, SeparateTargetTransfer


class CenteredTargetTransfer(SeparateTargetTransfer):
    def set_targets(self):
        super().set_targets()
        controller = self.transfer.controller
        self.original_place_pose = controller._place_pose
        controller._place_pose = self.center_second_box
        self.logged_center = False

    def center_second_box(self, scene, clearance=0.0):
        point, wrist = self.original_place_pose(scene, clearance)
        controller = self.transfer.controller
        if controller.batch_index != 1:
            return point, wrist
        offset = float(controller._expected_local_center[0])
        yaw = float(controller._target_box_reference["yaw"])
        shift = -offset * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        controller._expected_local_center[0] = 0.0
        if not self.logged_center:
            self.logged_center = True
            print(json.dumps({
                "event": "center_second_empty_box", "step": len(self.trace), "shift_m": shift.tolist(),
            }), flush=True)
        return point + shift, wrist


class CenteredTargetHybrid(SeparateTargetHybrid):
    def reset(self, context):
        instruction = " ".join(context.task.casefold().split())
        if "5 upright in each of the two target boxes" not in instruction:
            super().reset(context)
            return
        self.close()
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        self.active = CenteredTargetTransfer(config)
        self.active.reset(context)
