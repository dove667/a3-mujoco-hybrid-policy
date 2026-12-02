"""Run the hybrid policy on native task instructions and randomized grasp counts."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from complementary_batch_controller import SOURCE_PITCH_M
from eval_visual_four_deposits_2x10 import placed
from evaluate_nine_target_refresh import RefreshPolicy
from evaluate_public_fallback import RecordedVisualFallback
from evaluate_scheduled_deep_load import CountAwareDeepBatch
from evaluate_scheduled_deposit_clearance import LastBatchClearance, ScheduledClearancePolicy
from evaluate_two_cookie_alignment import TwoCookieSourceGoal
from instruction_policy import resolve_instruction


class HighApproachSchedule(LastBatchClearance):
    def act(self, observation, task=""):
        if len(self.later) == 2 and placed(self.later[-1]) and self.failure is None:
            transfer = self.schedule[-1]
            column, row_start, count = transfer
            estimate = self.estimator.first_group(5)
            start_y = estimate["goal_xyz_m"][1]
            yaw = estimate["source_pose_xy_yaw"][2]
            depth = start_y + (10 * column + row_start + (count - 5) / 2) * SOURCE_PITCH_M * np.cos(yaw)
            if count > 1 and .350 <= depth <= .370:
                try:
                    last = CountAwareDeepBatch(self.env, estimate, self.target_pose, self.control_step, transfer)
                except ValueError as error:
                    self.failure = str(error)
                else:
                    self.later.append(last)
                    print(json.dumps({"event": "fourth_group_high_approach", "step": self.control_step,
                                      "goal_xyz_m": last.second_goal.tolist()}), flush=True)
        return super().act(observation, task)


class UnifiedPublicPolicy(RefreshPolicy, ScheduledClearancePolicy):
    def reset(self, context):
        task, column, first = resolve_instruction(context.task)
        if task == "2x10" and column == 1 and first in (0, 1):
            self.policy = RecordedVisualFallback(context)
            print(json.dumps({"event": "public_visual_fallback", "first_grasp": first, "seed": context.seed}),
                  flush=True)
        else:
            super().reset(context)

    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if isinstance(getattr(branch, "geometry", None), LastBatchClearance):
            if first_grasp == 2:
                branch.estimator = TwoCookieSourceGoal(branch.estimator.base, 2)
            branch.geometry = HighApproachSchedule(actor, branch.estimator, first_grasp)
        return branch


def make_policy():
    return UnifiedPublicPolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("2x5", "2x10"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-column", choices=("1", "2", "3", "4"), default="1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    runner = make_cookie_benchmark(
        args.task, profile=args.profile, source_column=args.source_column,
        first_grasp="random" if args.task == "2x10" else None,
        max_steps=3200 if args.task == "2x10" else 500,
    )
    policy = UnifiedPublicPolicy(args.checkpoint, args.device)
    env = runner.create_env(render_cameras=False)
    observer = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observer, args.seed, env=env)
    finally:
        env.close()
    branch = policy.policy
    report = {
        "task": args.task, "native_report": asdict(result), "policy": type(branch).__name__,
        "checkpoint": str(args.checkpoint.resolve()), "rendered_frames": observer.rendered_frames,
        "grasp_attempts": getattr(branch, "grasp_attempts", []), "trace": getattr(branch, "trace", []),
    }
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
