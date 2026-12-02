"""Accept a supported longitudinal reset correction when the pose head drifts by two rows."""

import json

import numpy as np

from evaluate_scheduled_source_vision import RefinedSourceGoal
import evaluate_unified_candidate as unified
from visual_regrasp_goal import PITCH_M


class LongitudinalSourceGoal(RefinedSourceGoal):
    def observe_reset(self, observation):
        self.base.observe_reset(observation)
        count = len(self.indices)
        request = {
            "stage": "SELECT",
            "batch_index": 0,
            "source_column": 1,
            "source_extraction_seq": 0,
            "source_start_index": 0,
            "count": count,
            "planned_indices": self.indices,
            "requested_indices": self.indices,
            "taken_indices": [],
            "placed_indices": [],
        }
        group = self.vision.estimate(observation, request)["group"]
        nominal = np.asarray(self.first_group(count)["goal_xyz_m"][:2])
        delta = np.asarray(group["center"][:2]) - nominal
        confidence = float(group["confidence"])
        valid = np.isfinite(delta).all() and list(map(int, group["indices"])) == self.indices
        original_gate = confidence >= .30 and np.max(np.abs(delta)) <= PITCH_M
        longitudinal_gate = (
            confidence >= .60
            and abs(delta[0]) <= .004
            and PITCH_M < abs(delta[1]) <= 2 * PITCH_M
        )
        if valid and (original_gate or longitudinal_gate):
            self.base.pose[:2] += delta
        print(json.dumps({
            "event": "source_reset_longitudinal_gate",
            "delta_xy_m": delta.tolist(),
            "confidence": confidence,
            "accepted": bool(valid and (original_gate or longitudinal_gate)),
            "expanded_gate": bool(valid and longitudinal_gate),
        }), flush=True)


class SourceOffsetPolicy(unified.UnifiedPublicPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        estimator = getattr(branch, "estimator", None)
        if type(estimator) is RefinedSourceGoal:
            branch.estimator = LongitudinalSourceGoal(estimator.base, first_grasp)
            branch.geometry.estimator = branch.estimator
        return branch


if __name__ == "__main__":
    unified.UnifiedPublicPolicy = SourceOffsetPolicy
    unified.main()
