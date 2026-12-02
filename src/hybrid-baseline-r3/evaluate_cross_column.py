"""Evaluate a unified policy on explicit public source-column instructions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from evaluate_public_fallback import RecordedVisualFallback
from evaluate_unified_candidate import UnifiedPublicPolicy
from instruction_policy import resolve_instruction
from policy import VisualForcePolicy


class CrossColumnVisual(RecordedVisualFallback):
    def __init__(self, context):
        self.policy = VisualForcePolicy()
        self.policy.reset(context)
        self.trace = []


class CrossColumnHybrid(UnifiedPublicPolicy):
    def reset(self, context):
        _, column, _ = resolve_instruction(context.task)
        if column == 1:
            super().reset(context)
        else:
            self.policy = CrossColumnVisual(context)
            print(json.dumps({"event": "public_source_column_route", "column": column,
                              "vision_policy": self.policy.policy.selected_parent}), flush=True)

    def close(self):
        if isinstance(self.policy, RecordedVisualFallback):
            self.policy.policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("2x5", "2x10"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("column", choices=("2", "3", "4"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    runner = make_cookie_benchmark(
        args.task,
        profile=args.profile,
        source_column=args.column,
        first_grasp="random" if args.task == "2x10" else None,
        prompt_style="task",
        max_steps=500 if args.task == "2x5" else 3200,
    )
    env = runner.create_env(render_cameras=False)
    policy = CrossColumnHybrid(args.checkpoint, "cpu")
    observed = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observed, args.seed, env=env)
    finally:
        policy.close()
        env.close()
    if not isinstance(policy.policy, CrossColumnVisual):
        raise ValueError("The native task instruction did not activate the cross-column controller")
    report = {
        "task": args.task,
        "native_report": asdict(result),
        "policy": type(policy.policy).__name__,
        "route": policy.policy.policy.selected_parent,
        "rendered_frames": observed.rendered_frames,
        "trace": policy.policy.trace,
    }
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
