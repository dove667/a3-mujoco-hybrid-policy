"""Use the observed descent retry in a full native 9+1 evaluation."""

import json
from functools import partial

import numpy as np

from bench_narrow_single_grasp import NarrowSingleTransfer
from eval_visual_nine_plus_one_2x10 import ObservedNineTransfer
from evaluate_cpu import OnDemandBenchmark, evaluation
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_nine_cookie_grasp import LoadedGraspProbe
from visual_regrasp_goal import PITCH_M


class RetryingNinePick(LoadedGraspProbe):
    """Retreat and try at most one pitch in either direction after a contact timeout."""

    def reset(self, context):
        super().reset(context)
        self.offsets = iter((PITCH_M, -PITCH_M))
        self.retreat = None
        self.retreat_steps = 0
        self.next_goal = None

    def act(self, observation, task=""):
        pads = observation["observation.force"][12:14]
        if self.retreat is not None:
            self.retreat_steps += 1
            if max(pads) > 18.0 or self.retreat_steps > 85:
                self.geometry.advance("learned", "source_retry_retreat_limit")
                return super().act(observation, task)
            action, reached = self.geometry.cartesian_action(self.retreat, observation, 0.003)
            if reached:
                self.geometry.reset_grasp()
                self.geometry.insert_opening = 0.861
                self.geometry.set_goal(self.next_goal)
                self.retreat = None
            return action
        if (
            self.geometry.phase == "learned"
            and self.geometry.events[-1]["reason"] == "descend_timeout_or_force_limit"
            and 1.0 <= max(pads) < 18.0 and min(pads) < 0.8
        ):
            offset = next(self.offsets, None)
            if offset is not None:
                wrist = observation["observation.eef_pose"][:3]
                self.retreat = np.array([wrist[0], wrist[1], 0.846])
                self.next_goal = self.goal + [0, offset, 0]
                self.retreat_steps = 0
                print(json.dumps({"event": "nine_descent_retry", "offset_y_m": offset,
                                  "wrist_xyz_m": wrist.tolist(), "pads_n": pads.tolist()}), flush=True)
                return self.env.last_applied_action.copy()
        return super().act(observation, task)


class RetryingNineTransfer(ObservedNineTransfer):
    def __init__(self, source_goal, target_pose):
        super().__init__(source_goal, target_pose)
        self.pick = RetryingNinePick(source_goal, "nominal")
        self.pick.geometry.insert_opening = 0.861


class RetryingNineSchedule(NarrowSingleTransfer):
    def reset(self, context):
        super().reset(context)
        self.first_alignment_applied = False

    def act(self, observation, task=""):
        if self.nine is None and self.goal is not None:
            self.nine = RetryingNineTransfer(self.goal, self.target_pose)
            self.nine.bind_env(self.env)
            self.nine.reset(self.context)
            self.nine_start = self.control_step
        if (
            self.nine is not None and self.nine.pick.finished and not self.first_alignment_applied
            and self.nine.failure is None
        ):
            # Later source groups use the same corrected initial source anchor.
            self.goal = self.nine.pick.geometry.goal.copy()
            self.first_alignment_applied = True
            print(json.dumps({"event": "nine_source_anchor_at_lift", "goal_xyz_m": self.goal.tolist(),
                              "step": self.control_step}), flush=True)
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.make_cookie_benchmark = OnDemandBenchmark
    evaluation.PlanPrefixPolicy = partial(evaluation.PlanPrefixPolicy, device="cpu")
    evaluation.pin_egl_device = lambda: {"renderer": "Mesa EGL", "camera_schedule": "on demand"}
    evaluation.NarrowSingleTransfer = RetryingNineSchedule
    MAX_PHASE_STEPS["descend"] = 95
    evaluation.main()
