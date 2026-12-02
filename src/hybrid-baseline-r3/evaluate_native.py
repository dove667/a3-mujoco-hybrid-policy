"""Evaluate the instruction-selected A3 policy with optional supervised pose weights."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from camera_observation import OnDemandCameraPolicy
from instruction_policy import InstructionPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("2x5", "2x10"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-grasp", type=int, choices=range(10))
    parser.add_argument("--source-pose", type=Path)
    parser.add_argument("--target-pose", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if (args.task == "2x10") != (args.first_grasp is not None):
        parser.error("Specify --first-grasp only when constructing the 2×10 benchmark")
    if args.output.exists():
        parser.error("Output already exists")
    runner = make_cookie_benchmark(
        args.task, profile=args.profile, source_column="1", first_grasp=args.first_grasp,
        max_steps=500 if args.task == "2x5" else 3200,
        prompt_style="training" if args.task == "2x5" else "task",
    )
    policy = InstructionPolicy(args.checkpoint, args.device,
                               source_pose_2x5=args.source_pose, target_pose_two_view=args.target_pose)
    env = runner.create_env(render_cameras=False)
    observer = OnDemandCameraPolicy(policy, env)
    try:
        episode = runner.run_episode(observer, args.seed, env=env)
    finally:
        env.close()
    branch = policy.policy
    evidence = {
        "checkpoint": str(args.checkpoint.resolve()),
        "task": args.task,
        "native_report": asdict(episode),
        "policy": type(branch).__name__,
        "source_pose_2x5": str(policy.source_pose_2x5),
        "target_pose_two_view": str(policy.target_pose_two_view),
        "rendered_frames": observer.rendered_frames,
        "grasp_attempts": getattr(branch, "grasp_attempts", []),
        "trace": getattr(branch, "trace", []),
    }
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(evidence, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
