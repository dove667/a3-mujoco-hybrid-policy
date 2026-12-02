"""Compare the original and updated policies on the same native A3 scenes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

import eval_fast_two_view_deposit_2x5 as placement
from camera_observation import OnDemandCameraPolicy
from evaluate_cross_column import CrossColumnHybrid
from evaluate_fast_hold_pinch import HoldPinchPolicy
from evaluate_release import TeacherRelease
from evaluate_source_offset import SourceOffsetPolicy
from evaluate_unified_candidate import UnifiedPublicPolicy
import numpy as np


class IntegratedPolicy(CrossColumnHybrid, HoldPinchPolicy, SourceOffsetPolicy):
    """Apply the tested reset and carry updates under the public instruction router."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", "integrated"))
    parser.add_argument("task", choices=("2x5", "2x10"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--column", choices=("1", "2", "3", "4"), default="1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")

    policy_class = UnifiedPublicPolicy
    if args.variant == "integrated":
        policy_class = IntegratedPolicy
        TeacherRelease.opening_pose_local = np.asarray(json.loads(args.prior.read_text())["first_column_release_xyz_m"])
        if TeacherRelease.opening_pose_local.shape != (3,) or not np.isfinite(TeacherRelease.opening_pose_local).all():
            raise ValueError("Invalid first-column release prior")
        placement.FastFullColumnDeposit = TeacherRelease
    policy = policy_class(args.checkpoint, "cuda")
    runner = make_cookie_benchmark(
        args.task,
        profile=args.profile,
        source_column=args.column,
        first_grasp="random" if args.task == "2x10" else None,
        prompt_style="task" if args.column != "1" or args.task == "2x10" else "training",
        max_steps=500 if args.task == "2x5" else 3200,
    )
    env = runner.create_env(render_cameras=False)
    observed = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observed, args.seed, env=env)
    finally:
        if isinstance(policy, CrossColumnHybrid):
            policy.close()
        env.close()
    report = {
        "variant": args.variant,
        "task": args.task,
        "checkpoint": str(args.checkpoint),
        "native_report": asdict(result),
        "policy": type(policy.policy).__name__,
        "rendered_frames": observed.rendered_frames,
        "trace": getattr(policy.policy, "trace", []),
    }
    pending = args.output.with_suffix(".tmp")
    with pending.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
