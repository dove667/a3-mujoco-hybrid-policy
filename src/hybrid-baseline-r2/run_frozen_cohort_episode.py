"""Run a single manifest-defined native benchmark episode against a named policy."""

import argparse
import hashlib
import importlib
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.tasks.cookie_2x10_plan import Cookie2x10Plan
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy


def native_runner(case):
    task = case["task"]
    count = Cookie2x10Plan.from_seed("random", case["seed"]).first_grasp if task == "2x10" else None
    if count != case.get("expected_native_first_grasp"):
        raise ValueError(f"Native first grasp differs from manifest for seed {case['seed']}")
    column = str(case["source_column"]) if "source_column" in case else None
    return make_cookie_benchmark(
        task, profile=case["profile"], source_column=column, prompt_style=case["prompt_style"],
        first_grasp="random" if task == "2x10" else None, max_steps=case["max_steps"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy", help="Importable module:class accepting checkpoint and device")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    raw_manifest = args.manifest.read_bytes()
    manifest = json.loads(raw_manifest)
    rows = manifest["primary"] + manifest["scenario_probes"]
    cases = {row["seed"]: row for row in rows}
    if len(cases) != len(rows):
        parser.error("Manifest repeats a seed")
    if args.preflight:
        for case in rows:
            native_runner(case)
        print(json.dumps({"cases": len(rows), "primary": len(manifest["primary"]),
                          "scenario_probes": len(manifest["scenario_probes"])}))
        return

    if args.seed not in cases or not args.policy or args.checkpoint is None or args.output is None:
        parser.error("Running requires a manifest seed, policy, checkpoint, and output path")
    if args.output.exists():
        parser.error("Output already exists")
    module_name, policy_name = args.policy.split(":", 1)
    make_policy = getattr(importlib.import_module(module_name), policy_name)
    case = cases[args.seed]
    runner = native_runner(case)
    policy = make_policy(args.checkpoint, args.device)
    env = runner.create_env(render_cameras=False)
    observed = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observed, args.seed, env=env)
    finally:
        try:
            close = getattr(policy, "close", None)
            if callable(close):
                close()
        finally:
            env.close()
    metadata = result.randomization
    if (
        result.seed != args.seed or result.steps > case["max_steps"]
        or metadata["profile"] != case["profile"] or metadata["prompt_style"] != case["prompt_style"]
        or ("source_column" in case and metadata["source_column"] != case["source_column"])
        or metadata.get("first_grasp_count") != case.get("expected_native_first_grasp")
    ):
        raise ValueError(f"Native report violated the frozen protocol for seed {args.seed}")

    pending = args.output.with_suffix(".tmp")
    with pending.open("x") as stream:
        json.dump({
            "policy": args.policy, "checkpoint": str(args.checkpoint),
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(), "case": case,
            "native_report": asdict(result), "rendered_frames": observed.rendered_frames,
            "trace": getattr(getattr(policy, "policy", policy), "trace", []),
        }, stream, indent=2)
        stream.write("\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
