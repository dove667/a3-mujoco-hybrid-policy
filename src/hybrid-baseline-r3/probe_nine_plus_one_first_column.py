"""Stop at the visual 9+1 controller's handoff and measure the grasp failure."""

import argparse
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from eval_visual_first_deposit_2x10 import VisualPlacementPolicy
from eval_visual_nine_plus_one_2x10 import NinePlusOneGrasp
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_last_cookie_after_nine import LastCookieController
from visual_regrasp_goal import VisualRegraspGoal


class HoldActor:
    def __init__(self):
        self.model = SimpleNamespace(_action_queue=deque())
        self.env = None

    def reset(self, _context):
        self.step = 0

    def act(self, _observation, _task=""):
        return self.env.last_applied_action.copy()


class FirstColumnOnly(VisualPlacementPolicy):
    def bind_env(self, env):
        super().bind_env(env)
        self.actor.env = env

    @property
    def finished(self):
        return self.geometry.resume_step is not None

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.control_step == 1:
            self.env.render_cameras = False
        return action


class InsertionProbe(NinePlusOneGrasp):
    def __init__(self, actor, estimator, opening, centering, single_opening):
        super().__init__(actor, estimator)
        self.opening = opening
        self.centering = centering
        self.single_opening = single_opening
        self.centering_proof = None

    def act(self, observation, task=""):
        initializes_nine = self.nine is None
        original_goal = self.goal
        if initializes_nine and self.goal is not None and self.centering == "first":
            actual = np.array([*self.env.cookie_positions[:9, :2].mean(axis=0), self.goal[2]])
            self.centering_proof = {"visual": np.asarray(self.goal).tolist(), "native": actual.tolist()}
            self.goal = actual
        if ((self.centering == "complement" or self.single_opening is not None)
                and self.one is None and self.nine is not None and self.nine.finished
                and self.nine.failure is None and self.nine.deposit is not None and self.nine.deposit.failure is None):
            self.one_start = self.control_step
            self.one = LastCookieController(
                self.env, self.goal, self.estimator.pose[2], self.target_pose, self.control_step,
            )
            if self.single_opening is not None:
                self.one.grasp.insert_opening = self.single_opening
            if self.centering == "complement":
                planned = self.one.second_goal
                actual = np.array([*self.env.privileged_cookie_position(9)[:2], planned[2]])
                self.centering_proof = {"visual": planned.tolist(), "native": actual.tolist()}
                self.one.second_goal = actual
                self.one.grasp.events.clear()
                self.one.grasp.reset_grasp()
                self.one.grasp.set_goal(actual)
        try:
            action = super().act(observation, task)
        finally:
            self.goal = original_goal
        if initializes_nine and self.nine is not None:
            self.nine.pick.geometry.insert_opening = self.opening
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--nine-insert-opening", type=float, choices=(0.861, 0.890), default=0.861)
    parser.add_argument("--native-center", choices=("none", "first", "complement"), default="none")
    parser.add_argument("--single-insert-opening", type=float, choices=(0.055, 0.080))
    args = parser.parse_args()
    torch.set_num_threads(2)
    directory = Path(__file__).resolve().parent
    root = directory.parent
    MAX_PHASE_STEPS["close"] = 65
    actor = HoldActor()
    estimator = VisualRegraspGoal(
        directory / "source-occupancy-seed-isolated-weights/current-lr-1e-03-step-0900.pt",
        directory / "reset-pose-2x10-weights/lr-3e-04-step-0400.pt",
        torch.device("cpu"),
    )
    geometry = InsertionProbe(actor, estimator, args.nine_insert_opening, args.native_center, args.single_insert_opening)
    policy = FirstColumnOnly(actor, geometry, estimator, root / "target-pose-probe-2x10/model.pt")
    benchmark = make_cookie_benchmark("2x10", profile=args.profile, source_column="1", first_grasp=9, max_steps=3200)
    env = benchmark.create_env(render_cameras=True)
    try:
        result = benchmark.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    nine, one = geometry.nine, geometry.one
    args.output.write_text(json.dumps({
        "seed": args.seed, "profile": args.profile, "steps": result.steps, "target_count": result.cookies_in_target,
        "source_count": result.cookies_in_source, "fallback_step": geometry.resume_step,
        "nine_insert_opening": args.nine_insert_opening,
        "single_insert_opening": args.single_insert_opening,
        "native_center_diagnostic": args.native_center, "centering": geometry.centering_proof,
        "source_pose_xy_yaw": estimator.pose.tolist(), "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "nine": {"events": nine.pick.geometry.events, "goal": nine.pick.goal.tolist(), "failure": nine.failure,
                 "deposit_failure": nine.deposit.failure if nine.deposit else None} if nine else None,
        "one": {"events": one.grasp.events, "goal": one.second_goal.tolist(), "finish_phase": one.grasp.phase,
                "start": geometry.one_start, "failure": one.failure,
                "deposit_failure": one.second_deposit.failure if one.second_deposit else None} if one else None,
        "diagnostic_tail": [{key: row[key] for key in ("step", "wrist_xyz", "opening", "pads_n", "target_ids")}
                            for row in policy.trace[-12:]],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
