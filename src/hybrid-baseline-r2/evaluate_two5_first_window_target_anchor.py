"""Give both placements room by correcting a stale first target-box reference."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from evaluate_bounded_second_window_grasp import (
    IntegratedBoundedSecondColumnGrasp,
    ReferencedSecondGrasp,
)
from fit import LABEL_CENTER, LABEL_SCALE, crop, make_model


class FirstWindowTargetAnchor(ReferencedSecondGrasp):
    def reset(self, context):
        super().reset(context)
        self.first_rgb = None
        self.target_samples = None

    def act(self, observation, task=""):
        initial = not self.trace
        action = super().act(observation, task)
        if initial:
            self.first_rgb = np.asarray(observation["observation.images.front"]).copy()
        return action

    @torch.inference_mode()
    def select_groups(self):
        super().select_groups()
        if self.second_column_x is None or self.first_rgb is None:
            return
        second_rgb = np.asarray(self.source_observation["observation.images.front"])
        images = [self.first_rgb, second_rgb]
        if any(not np.any(image) for image in images):
            return
        pixels = np.stack([crop(image[:, :, ::-1]) for image in images])
        model = make_model().eval()
        path = Path(os.environ["A3_WINDOW_TARGET_ANCHOR_WEIGHTS"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        predicted = model(torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255).numpy()
        self.target_samples = predicted[:, 0] * LABEL_SCALE[0] + LABEL_CENTER[0]

    def start_transfer(self):
        super().start_transfer()
        estimate = self.target_samples
        if estimate is None or not np.all(np.isfinite(estimate)) or np.ptp(estimate) > 0.004:
            return

        control = self.transfer.controller
        place_pose = control._place_pose
        checked = False

        def place_with_first_lane_margin(scene, clearance=0.0):
            nonlocal checked
            reference = control._target_box_reference or {}
            live = scene.get("target_box") or {}
            held = scene.get("held") or {}
            if (checked or control.batch_index != 0 or control.stage != "TRANSPORT" or control._place_box_frozen
                    or reference.get("center") is None
                    or (live.get("visible") and not live.get("occluded") and float(live.get("confidence") or 0) >= 0.65)
                    or held.get("count") != 5 or float(held.get("pose_confidence") or 0) < 0.65):
                return place_pose(scene, clearance)

            checked = True
            center = np.array(reference["center"], dtype=float)
            delta = float(np.median(estimate) - center[0])
            correction = float(np.clip(delta, -0.018, 0.018))
            applied = 0.008 <= abs(delta) <= 0.023 and float(reference.get("confidence") or 0) < 0.65
            print(json.dumps({
                "event": "correct_first_window_target_x",
                "step": len(self.trace),
                "box_x_m": float(center[0]),
                "camera_estimates_m": estimate.tolist(),
                "shift_mm": 1000 * correction,
                "applied": applied,
            }), flush=True)
            if applied:
                center[0] += correction
                control._target_box_reference = {**reference, "center": center}
            return place_pose(scene, clearance)

        control._place_pose = place_with_first_lane_margin


class IntegratedFirstWindowTargetAnchor(IntegratedBoundedSecondColumnGrasp):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = FirstWindowTargetAnchor(output=None, active_view=True)
        self.active.reset(self.context)
