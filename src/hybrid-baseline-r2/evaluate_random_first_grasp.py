"""Evaluate the current hybrid with the simulator's native random first-grasp mode."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from evaluate_coverage_pose_gate import PoseGatedCoveragePolicy
from evaluate_scheduled_first_tracking import GuidedScheduledPolicy


class RandomGraspPolicy(PoseGatedCoveragePolicy, GuidedScheduledPolicy):
    """Compose the task-specific controllers behind the native instruction router."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    runner = make_cookie_benchmark(
        "2x10", profile=args.profile, source_column="1", first_grasp="random",
        max_steps=3200, prompt_style="task",
    )
    policy = RandomGraspPolicy(args.checkpoint, args.device)
    env = runner.create_env(render_cameras=False)
    observed = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observed, args.seed, env=env)
    finally:
        env.close()
    summary = {
        "task": "2x10", "native_report": asdict(result), "checkpoint": str(args.checkpoint.resolve()),
        "policy": type(policy.policy).__name__, "rendered_frames": observed.rendered_frames,
        "grasp_attempts": getattr(policy.policy, "grasp_attempts", []),
        "trace": getattr(policy.policy, "trace", []),
    }
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
