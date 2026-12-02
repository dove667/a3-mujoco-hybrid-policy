"""Record public inputs and controller traces without changing action selection."""

import json
import os
from pathlib import Path

import cv2

from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy


class UnifiedVisualCapacityDiagnostics(UnifiedVisualCapacityPolicy):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.frames = Path(os.environ["A3_PUBLIC_FRAME_DIR"])
        self.frames.mkdir()
        self.steps = 0

    @property
    def trace(self):
        try:
            controller = self.inner.policy
        except AttributeError:
            controller = getattr(self.inner, "active", None)
        return self.events + list(getattr(controller, "trace", []))

    def act(self, observation, task=""):
        if self.steps % 25 == 0:
            images = {}
            for camera in ("front", "left_wrist", "right_wrist"):
                name = f"{self.steps:04d}-{camera}.jpg"
                rgb = observation[f"observation.images.{camera}"]
                saved = cv2.imwrite(str(self.frames / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if not saved:
                    raise OSError(f"Could not save diagnostic frame {name}")
                images[camera] = name
            row = {"step": self.steps, "images": images}
            for key in ("observation.state", "observation.eef_pose", "observation.force"):
                row[key] = observation[key].tolist()
            with (self.frames / "public-frames.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        action = super().act(observation, task)
        self.steps += 1
        return action
