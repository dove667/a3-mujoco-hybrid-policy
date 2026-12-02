"""Anchor a stereo-confirmed five-piece grasp to its observed source column."""

import json

import numpy as np

from evaluate_window_stereo_first_group import IntegratedWindowStereoFirstGroup, StereoFirstGroup
from read_stereo_window_center import observe_window_center
from v10_leaves_17e0363838a9.two5_inner.rule_controller import PAD_OFFSET
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class StereoLateralAlignment(StereoFirstGroup):
    SOURCE_STAGES = {
        "SELECT", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN",
        "XY_COARSE", "ALIGN_OBSERVE", "ALIGN_RETURN",
    }

    def select_groups(self):
        super().select_groups()
        self.stereo_x = None
        if len(self.plan) == 2 and "lateral" in self.view.modified_views:
            row = self.plan[0]
            vision = VisionEstimator(self.view.config)
            vision.reset(self.context)
            self.stereo_x = observe_window_center(
                vision, self.source_observation, row["column"], row["start"],
            )

    def start_transfer(self):
        super().start_transfer()
        if self.stereo_x is None:
            return
        control = self.transfer.controller
        estimate = self.transfer.vision.estimate
        logged_adjustment = set()

        def bounded(point):
            position = np.asarray(point, dtype=float).copy()
            position[0] = np.clip(position[0], self.stereo_x - 0.004, self.stereo_x + 0.004)
            return position

        def estimate_in_column(observation, request):
            scene = estimate(observation, request)
            stage = request["stage"]
            if request["batch_index"] or stage not in self.SOURCE_STAGES:
                return scene
            adjustment = 0.0
            group = scene.get("group") or {}
            if group.get("center") is not None:
                observed = np.asarray(group["center"])
                group["center"] = bounded(observed)
                adjustment = abs(group["center"][0] - observed[0])
            local = scene.get("local_align") or {}
            if local.get("state") in {"aligned", "correct"}:
                wrist, rotation = control._snapshot_pose(observation)
                pad = wrist + rotation @ PAD_OFFSET
                desired = local.get("desired_pad_mid_world")
                if desired is None and local.get("correction_world") is not None:
                    desired = pad + np.asarray(local["correction_world"])
                if desired is not None:
                    local["desired_pad_mid_world"] = bounded(desired)
                    local["correction_world"] = local["desired_pad_mid_world"] - pad
                    adjustment = max(adjustment, abs(local["desired_pad_mid_world"][0] - desired[0]))
            if adjustment > 0.001 and stage not in logged_adjustment:
                logged_adjustment.add(stage)
                print(json.dumps({"event": "stereo_source_cross_alignment", "stage": stage,
                                  "step": len(self.trace), "source_x_m": self.stereo_x,
                                  "adjustment_mm": adjustment * 1000}), flush=True)
            return scene

        self.transfer.vision.estimate = estimate_in_column


class IntegratedWindowStereoLateral(IntegratedWindowStereoFirstGroup):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = StereoLateralAlignment(output=None, active_view=True)
        self.active.reset(self.context)
