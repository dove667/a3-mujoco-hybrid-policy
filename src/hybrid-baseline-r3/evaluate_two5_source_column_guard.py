"""Bound 2×5 source alignment to the selected column using reset RGB."""

import json
import os
import sys

import numpy as np

import evaluate_cross_column as evaluation
from audit_two10_source_anchor import LearnedSourceAnchor
from evaluate_inner_transport_clearance import ElevatedTransport
from v10_leaves_17e0363838a9.two5_inner.rule_controller import PAD_OFFSET


class GuardedSourceColumn(ElevatedTransport):
    alignment_stages = {
        "SELECT", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN", "XY_COARSE",
        "ALIGN_OBSERVE", "ALIGN_RETURN",
    }

    def __init__(self, context):
        super().__init__(context)
        self.anchor = None
        self.guarded_batches = set()

    def act(self, observation, task=""):
        if self.policy.selected_parent == "two5_inner" and self.anchor is None:
            estimator = self.policy.active.vision
            self.anchor = LearnedSourceAnchor(estimator.config, os.environ["A3_SOURCE_ANCHOR_WEIGHTS"])
            self.anchor.read(observation)
            self.original_estimate = estimator.estimate
            estimator.estimate = self.estimate
        return super().act(observation, task)

    def estimate(self, observation, request):
        scene = self.original_estimate(observation, request)
        if request["stage"] not in self.alignment_stages or request["count"] != 5:
            return scene
        center_x, _ = self.anchor.group_xy(request["source_column"], request["source_start_index"], 5)
        if not np.isfinite(center_x):
            return scene
        group = scene.get("group") or {}
        group_center = group.get("center")
        local = scene.get("local_align") or {}
        desired = None
        if local.get("state") in ("aligned", "correct"):
            desired = local.get("desired_pad_mid_world")
            if desired is None and local.get("correction_world") is not None:
                wrist, rotation = self.policy.active.controller._snapshot_pose(observation)
                desired = wrist + rotation @ PAD_OFFSET + local["correction_world"]

        batch = request["batch_index"]
        valid_centers = [
            center for center, measurement in ((group_center, group), (desired, local))
            if center is not None and measurement.get("confidence", 0.0) >= 0.6
            and np.isfinite(center[0])
        ]
        largest_error = max((abs(center[0] - center_x) for center in valid_centers), default=0.0)
        if batch not in self.guarded_batches:
            if largest_error < 0.017:
                return scene
            self.guarded_batches.add(batch)
            print(json.dumps({
                "event": "guard_source_column",
                "step": len(self.trace),
                "batch": batch,
                "center_x_m": float(center_x),
                "disagreement_mm": largest_error * 1000,
            }), flush=True)

        bounds = (center_x - 0.008, center_x + 0.008)
        if group_center is not None:
            corrected = np.asarray(group_center, dtype=float).copy()
            corrected[0] = np.clip(corrected[0], *bounds)
            group["center"] = corrected
        if desired is not None:
            corrected = np.asarray(desired, dtype=float).copy()
            corrected[0] = np.clip(corrected[0], *bounds)
            local["desired_pad_mid_world"] = corrected
        return scene


if __name__ == "__main__":
    variant = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    variants = {"baseline": ElevatedTransport, "candidate": GuardedSourceColumn}
    if variant not in variants:
        raise SystemExit("First argument must be baseline or candidate")
    evaluation.CrossColumnVisual = variants[variant]
    evaluation.main()
