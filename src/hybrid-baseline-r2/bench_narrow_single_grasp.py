"""Evaluate the full 9+1 plan with the smaller insertion width from reset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import HoldCommands
from eval_visual_full_nine_plus_one_2x10 import FullNinePlusOneGrasp, FullNinePlusOnePolicy
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_last_cookie_after_nine import LastCookieController
from probe_nine_plus_one_first_column import HoldActor
from probe_nine_plus_one_second_column import DeepSingleCookieGrasp
from visual_regrasp_goal import VisualRegraspGoal

OPENING = 0.055


class ExtendedLastCookieGrasp(DeepSingleCookieGrasp):
    max_goal_y = 0.405


class NarrowSingleTransfer(FullNinePlusOneGrasp):
    def __init__(self, actor, estimator, extended_reach=False):
        super().__init__(actor, estimator)
        self.extended_reach = extended_reach

    def act(self, observation, task=""):
        nine = self.nine
        if self.one is None and nine is not None and nine.finished and not nine.failure and not nine.deposit.failure:
            self.one_start = self.control_step
            self.one = LastCookieController(
                self.env, self.goal, self.estimator.pose[2], self.target_pose, self.one_start,
            )
            self.one.grasp.insert_opening = OPENING
        return super().act(observation, task)

    def make_final_grasp(self):
        if self.extended_reach:
            grasp = ExtendedLastCookieGrasp(HoldCommands(self.env), "fast")
            grasp.bind_env(self.env)
            grasp.set_load(1)
            grasp.events = []
            grasp.reset_grasp()
            grasp.set_goal(self.final_goal)
        else:
            grasp = super().make_final_grasp()
        grasp.insert_opening = OPENING
        return grasp


class ResetCameraPolicy(FullNinePlusOnePolicy):
    def bind_env(self, env):
        super().bind_env(env)
        self.actor.env = env

    @property
    def finished(self):
        return self.geometry.resume_step is not None or super().finished

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.control_step == 1:
            self.env.render_cameras = False
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--extended-reach", action="store_true")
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
    geometry = NarrowSingleTransfer(actor, estimator, args.extended_reach)
    policy = ResetCameraPolicy(actor, geometry, estimator, root / "target-pose-probe-2x10/model.pt")
    runner = make_cookie_benchmark("2x10", profile=args.profile, source_column="1", first_grasp=9, max_steps=3200)
    env = runner.create_env(render_cameras=True)
    try:
        score = runner.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    nine, one = geometry.nine, geometry.one
    evidence = {
        "seed": args.seed, "task": "2x10", "native_report": asdict(score),
        "renderer": "mesa_software_egl_at_reset", "single_insert_opening": OPENING,
        "extended_reach": args.extended_reach,
        "source_pose_xy_yaw": estimator.pose.tolist(), "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "nine_start_step": geometry.nine_start, "complement_start_step": geometry.one_start,
        "actor_resume_step": geometry.resume_step,
        "nine": {"grasp": nine.pick.geometry.events, "handoffs": nine.handoffs, "failure": nine.failure,
                 "placement_failure": nine.deposit.failure if nine.deposit else None} if nine else None,
        "complement": {"grasp": one.grasp.events, "handoffs": one.handoff, "failure": one.failure,
                       "placement_failure": one.second_deposit.failure if one.second_deposit else None}
        if one else None,
        "second_column": geometry.second_column_evidence(), "trace": policy.trace,
    }
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
