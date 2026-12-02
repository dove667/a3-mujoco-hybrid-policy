"""Validate a reset RGB anchor against adjacent-column drift during local alignment."""

import json
from pathlib import Path

import numpy as np

import evaluate_cross_column as evaluation
from audit_two10_source_anchor import LearnedSourceAnchor
from evaluate_two10_initial_view import InnerInitialView
from v10_leaves_17e0363838a9.two10_inner.rule_controller import PAD_OFFSET


class AnchoredInner(InnerInitialView):
    SOURCE_STAGES = {"SELECT", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN", "XY_COARSE",
                     "ALIGN_OBSERVE", "ALIGN_RETURN"}

    def __init__(self, context):
        super().__init__(context)
        self.anchored_batches = set()
        self.anchor = None

    def act(self, observation, task=""):
        if self.policy.selected_parent == "two10_inner" and self.anchor is None:
            parent = self.policy.active
            branch = Path(__file__).resolve().parents[2] / "second-regrasp-film"
            checkpoint = branch / "reset-pose-2x10-weights/lr-3e-04-step-0400.pt"
            self.anchor = LearnedSourceAnchor(parent.vision.config, checkpoint)
            self.anchor.read(observation)
            self.original_estimate = parent.vision.estimate
            parent.vision.estimate = self.estimate_with_anchor
        return super().act(observation, task)

    def estimate_with_anchor(self, observation, request):
        scene = self.original_estimate(observation, request)
        if request["stage"] not in self.SOURCE_STAGES or request["count"] < 1:
            return scene
        anchor_x, _ = self.anchor.group_xy(request["source_column"], request["source_start_index"],
                                          request["count"])
        if not np.isfinite(anchor_x):
            return scene
        window = (anchor_x - .008, anchor_x + .008)
        group = scene.get("group")
        adjustment = 0.0
        if group and group.get("center") is not None:
            center = np.array(group["center"], dtype=float)
            shift = float(np.clip(center[0], *window) - center[0])
            center[0] += shift
            group["center"] = center
            adjustment = abs(shift)
        local = scene.get("local_align") or {}
        if local.get("state") in ("aligned", "correct"):
            wrist, rotation = self.policy.active.controller._snapshot_pose(observation)
            pad = wrist + rotation @ PAD_OFFSET
            desired = local.get("desired_pad_mid_world")
            if desired is None and local.get("correction_world") is not None:
                desired = pad + local["correction_world"]
            if desired is not None:
                desired = np.array(desired, dtype=float)
                shift = float(np.clip(desired[0], *window) - desired[0])
                desired[0] += shift
                local["desired_pad_mid_world"] = desired
                adjustment = max(adjustment, abs(shift))
        batch = request["batch_index"]
        if adjustment > 0 and batch not in self.anchored_batches:
            self.anchored_batches.add(batch)
            print(json.dumps({"event": "anchor_source_column", "step": len(self.trace), "batch": batch,
                              "anchor_x_m": float(anchor_x), "adjustment_mm": adjustment * 1000}), flush=True)
        return scene


if __name__ == "__main__":
    evaluation.CrossColumnVisual = AnchoredInner
    evaluation.main()
