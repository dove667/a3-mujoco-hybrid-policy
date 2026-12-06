"""Seek a distinct high wrist view when the outer source group remains uncertain."""

import json

import numpy as np

from evaluate_two5_row_and_lift import RowAndLift


class DiverseSourceViews:
    def __init__(self, controller, trace):
        self.controller = controller
        self.trace = trace
        self.original_select = controller._select
        self.attempts = {}
        controller._select = self.select

    def select(self, scene):
        selected = self.original_select(scene)
        controller = self.controller
        group = scene.get("group") or {}
        target = scene.get("target_box") or {}
        source = scene.get("source_box") or {}
        batch = controller.batch_index
        attempts = self.attempts.get(batch, 0)
        if (
            selected or controller.phase_steps <= 12 or controller._source_recovery_count < 1
            or attempts >= 2 or controller.remaining_steps < 70
            or not 0.05 <= group.get("confidence", 0) < 0.15
            or max(controller._touch(controller._obs)) >= 0.12
            or target.get("center") is None or source.get("center") is None
        ):
            return selected

        aim = np.array(group.get("center"), dtype=float)
        if aim.shape != (3,) or not np.isfinite(aim).all():
            return False
        yaw = float(source.get("yaw", 0.0))
        row = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        wrist, _ = controller._snapshot_pose(controller._obs)
        # Move the camera footprint along the source row and retain its current clearance.
        aim += row * (0.018 if attempts == 0 else -0.018)
        view = controller._f_planner.observation_target(
            controller, controller._obs, aim, min_height=float(wrist[2] + 0.012),
        )
        if view is None or np.linalg.norm(view[0] - wrist) < 0.012:
            return False

        position, rotation, pitch = view
        self.attempts[batch] = attempts + 1
        controller._source_observe_pose = (position, rotation)
        controller._source_recovery_count += 1
        controller._event("source_reobserve", "bounded alternate wrist view for low group confidence")
        controller._advance("SOURCE_OBSERVE")
        print(json.dumps({
            "event": "outer_source_view_diversity", "step": len(self.trace), "batch": batch,
            "confidence": group["confidence"], "pitch_deg": pitch, "position_m": position.tolist(),
        }), flush=True)
        return True


class OuterViewDiversity(RowAndLift):
    def reset(self, context):
        super().reset(context)
        self.view_search = None
        policy = getattr(self.controller, "policy", None)
        if getattr(policy, "selected_parent", None) == "two5_outer":
            controller = policy.active.controller
            if controller._f_planner is not None:
                self.view_search = DiverseSourceViews(controller, self.controller.trace)
