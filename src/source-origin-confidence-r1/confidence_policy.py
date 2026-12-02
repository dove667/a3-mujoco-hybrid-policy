"""Use validation-calibrated uncertainty for the learned public source X anchor."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import evaluate_two10_column_anchor
from alternate_course_policy import make_candidate as make_existing_candidate
from source_origin_policy import SourceOriginAnchor
from v10_leaves_17e0363838a9.two10_inner.rule_controller import PAD_OFFSET


class CalibratedSourceAnchor(SourceOriginAnchor):
    def __init__(self, config, weights):
        super().__init__(config, weights)
        calibration = json.loads(Path(os.environ['A3_SOURCE_X_CALIBRATION']).read_text())
        fingerprint = hashlib.sha256(Path(os.environ['A3_SOURCE_ORIGIN_WEIGHTS']).read_bytes()).hexdigest()
        if fingerprint != calibration['weight_sha256']:
            raise ValueError('Source confidence calibration belongs to a different model')
        self.radius_m = float(calibration['radius_m'])
        if not 0 < self.radius_m <= .008:
            raise ValueError('Invalid calibrated source bound')
        print(json.dumps({'event': 'calibrated_source_x_bound', 'radius_m': self.radius_m,
                          'basis': calibration['basis']}), flush=True)


def estimate_with_anchor(self, observation, request):
        scene = self.original_estimate(observation, request)
        if request["stage"] not in self.SOURCE_STAGES or request["count"] < 1:
            return scene
        anchor_x, _ = self.anchor.group_xy(request["source_column"], request["source_start_index"],
                                          request["count"])
        if not np.isfinite(anchor_x):
            return scene
        window = (anchor_x - self.anchor.radius_m, anchor_x + self.anchor.radius_m)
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


def make_candidate():
    evaluate_two10_column_anchor.LearnedSourceAnchor = CalibratedSourceAnchor
    evaluate_two10_column_anchor.AnchoredInner.estimate_with_anchor = estimate_with_anchor
    return make_existing_candidate()
