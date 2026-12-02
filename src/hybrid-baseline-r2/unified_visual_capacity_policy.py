"""Select a development controller from RGB under one filling instruction."""

import json
import os
from dataclasses import replace

import cv2
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from audit_available_source_columns import read_source_groups
from evaluate_two5_source_order_by_reach import IntegratedSourceOrderByReach
from train_target_capacity_rgb_advanced import make_model
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator

UNIFIED_PROMPT = "Fill the target box."


class UnifiedVisualCapacityPolicy:
    """Infer initial capacity and source choice before invoking existing controllers."""

    action_mode = "joint_position"

    def __init__(self, checkpoint, device):
        self.capacity = make_model().eval()
        saved = torch.load(os.environ["A3_CAPACITY_WEIGHTS"], map_location="cpu", weights_only=True)
        self.capacity.load_state_dict(saved["weights"])
        self.inner = IntegratedSourceOrderByReach(checkpoint, device)
        # Controllers receive public camera observations, with no environment handle.
        self.inner.bind_env(None)
        self.started = False
        self.events = []

    def reset(self, context):
        self.close()
        self.context = replace(context, task=UNIFIED_PROMPT, seed=0)
        self.started = False
        self.events = []

    @property
    def finished(self):
        return self.started and self.inner.finished

    @property
    def policy(self):
        return self

    @property
    def trace(self):
        active = getattr(self.inner, "active", None)
        return self.events + list(getattr(active, "trace", []))

    def choose_capacity(self, observation):
        images = []
        for camera in ("front", "left_wrist"):
            image = cv2.resize(observation[f"observation.images.{camera}"], (128, 96))
            images.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255)
        with torch.inference_mode():
            probability = self.capacity(torch.cat(images)[None]).softmax(1)[0]
        return (10 if int(probability.argmax()) == 0 else 20), float(probability[1])

    def choose_source_column(self, observation):
        vision = VisionEstimator(load_config(resource_root() / "configs/cookie_batch.yaml"))
        vision.reset(self.context)
        readings = read_source_groups(vision, observation)
        scores = {
            column: sum(
                row["count_interval"][0] for row in readings
                if row["column"] == column and row["state"] == "present"
            )
            for column in (2, 3)
        }
        # Start with the two interior columns supported by the current large-box path.
        column = max((2, 3), key=lambda candidate: scores[candidate])
        return column, readings

    def start(self, observation):
        capacity, probability_20 = self.choose_capacity(observation)
        readings = []
        column = None
        if capacity == 10:
            internal_plan = "Transfer 10 available cookies from available source columns into the target box."
        else:
            column, readings = self.choose_source_column(observation)
            internal_plan = (
                f"Transfer 20 cookies from source column {column} into the target box. "
                "Grasp 5 cookies first, then 5."
            )
        self.inner.reset(replace(self.context, task=internal_plan))
        self.internal_plan = internal_plan
        self.started = True
        event = {
            "event": "unified_visual_initial_plan", "policy_prompt": UNIFIED_PROMPT,
            "capacity": capacity, "probability_20": probability_20,
            "selected_column": column, "source_readings": readings,
            "internal_plan": internal_plan, "policy_seed": self.context.seed,
        }
        self.events.append(event)
        print(json.dumps(event), flush=True)

    def act(self, observation, task=""):
        if not self.started:
            self.start(observation)
        return self.inner.act(observation, self.internal_plan)

    def close(self):
        self.inner.close()
