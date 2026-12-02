"""Allow a high-confidence first two-cookie estimate beyond one row of reset disagreement."""

import json

import numpy as np

import evaluate_native
from evaluate_scheduled_first_tracking import GuidedFirstGroup, GuidedScheduledPolicy
from evaluate_scheduled_source_vision import RefinedSourceGoal
from visual_regrasp_goal import PITCH_M


class TwoCookieSourceGoal(RefinedSourceGoal):
    def observe_reset(self, observation):
        self.base.observe_reset(observation)
        request = {
            "stage": "SELECT", "batch_index": 0, "source_column": 1, "source_extraction_seq": 0,
            "source_start_index": 0, "count": 2, "planned_indices": [0, 1],
            "requested_indices": [0, 1], "taken_indices": [], "placed_indices": [],
        }
        group = self.vision.estimate(observation, request)["group"]
        original = np.asarray(self.first_group(2)["goal_xyz_m"][:2])
        delta = np.asarray(group["center"][:2]) - original
        confidence = float(group["confidence"])
        valid = np.isfinite(delta).all() and list(map(int, group["indices"])) == [0, 1]
        if valid and confidence >= .30 and np.max(np.abs(delta)) <= PITCH_M:
            selected = delta
        elif (valid and confidence >= .72 and abs(delta[0]) <= .005
              and PITCH_M < abs(delta[1]) <= 1.5 * PITCH_M):
            selected = np.array([0., delta[1]])
        else:
            selected = np.zeros(2)
        self.base.pose[:2] += selected
        print(json.dumps({"event": "two_cookie_source_alignment", "delta_xy_m": delta.tolist(),
                          "applied_xy_m": selected.tolist(), "confidence": confidence}), flush=True)


class TwoCookieAlignmentPolicy(GuidedScheduledPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if first_grasp == 2 and isinstance(getattr(branch, "geometry", None), GuidedFirstGroup):
            branch.estimator = TwoCookieSourceGoal(branch.estimator.base, 2)
            branch.geometry.estimator = branch.estimator
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = TwoCookieAlignmentPolicy
    evaluate_native.main()
