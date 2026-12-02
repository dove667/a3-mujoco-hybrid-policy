"""Route a five-per-box instruction using two high-view RGB box fits."""

import json
from dataclasses import replace

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from audit_visual_target_instances import ActiveDetector
from evaluate_prefilled_row_anchor import PrefilledRowAnchor
from v10_leaves_17e0363838a9.two5_inner.policy import make_policy_b


class TwoTargetTransfer:
    action_mode = "cartesian_delta"

    def __init__(self, config):
        self.viewer = ActiveDetector(config, 0.29)
        self.transfer = None
        self.finished = False
        self.trace = []

    def reset(self, context):
        self.context = context
        self.viewer.reset(context)

    def select_targets(self):
        wrist_xy = np.array(self.viewer.achieved[:2])
        candidates = [
            item for item in self.viewer.detections
            if item["contour_iou"] >= 0.80 and np.linalg.norm(np.array(item["pose"][:2]) - wrist_xy) <= 0.30
        ]
        if len(candidates) != 2:
            return False
        far, near = sorted(candidates, key=lambda item: item["pose"][1])
        if np.linalg.norm(np.array(near["pose"][:2]) - far["pose"][:2]) < 0.075:
            return False
        self.targets = (near, far)
        return True

    def set_targets(self):
        self.transfer = make_policy_b()
        task = "Transfer 10 cookies from source column 2 into the target box."
        self.transfer.reset(replace(self.context, task=task))
        self.transfer.controller.set_budget(3200 - len(self.trace))
        self.original_estimate = self.transfer.vision.estimate
        self.transfer.vision.estimate = self.estimate
        print(json.dumps({"event": "two_public_box_poses", "targets": self.targets}), flush=True)

    def estimate(self, observation, request):
        scene = self.original_estimate(observation, request)
        box = scene["target_box"]
        batch = min(self.transfer.controller.batch_index, 1)
        pose = self.targets[batch]["pose"]
        return {**scene, "target_box": {
            **box, "center": np.array([pose[0], pose[1], box["center"][2]]), "yaw": pose[2],
            "confidence": self.targets[batch]["contour_iou"], "anchor_confirmed": True,
        }}

    def act(self, observation, task=""):
        if self.transfer is None:
            action = self.viewer.act(observation, task)
            phase = "OBSERVE_TARGETS"
            if self.viewer.finished:
                if self.viewer.stop_reason == "reached" and self.select_targets():
                    self.set_targets()
                else:
                    self.finished = True
        else:
            action = self.transfer.act(observation, task)
            self.finished = self.transfer.finished
            phase = self.transfer.phase_name

        self.trace.append({
            "step": len(self.trace), "phase": phase, "action": action.tolist(),
            "wrist_xyz": observation["observation.eef_pose"][:3].tolist(),
            "opening": float(observation["observation.state"][7]),
        })
        return action

    def close(self):
        if self.transfer is not None:
            self.transfer.close()


class TwoTargetHybrid(PrefilledRowAnchor):
    def reset(self, context):
        instruction = " ".join(context.task.casefold().split())
        if "5 upright in each of the two target boxes" in instruction:
            self.close()
            config = load_config(resource_root() / "configs/cookie_batch.yaml")
            self.active = TwoTargetTransfer(config)
            self.active.reset(context)
        else:
            super().reset(context)

    @property
    def policy(self):
        if isinstance(self.active, TwoTargetTransfer):
            return self.active
        return super().policy
