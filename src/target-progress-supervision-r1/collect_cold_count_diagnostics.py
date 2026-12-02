"""Replay sealed actions to build cold public-image count diagnostics on CPU."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

import numpy as np

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_target_motion_replay import ReplayAudit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CountReplay(ReplayAudit):
    def __init__(self, environment, actions, frame_steps):
        super().__init__(environment, actions)
        self.frame_steps = frame_steps
        self.counts = {}
        self.max_force_error = 0.0

    def act(self, observation, task=""):
        step = len(self.rows)
        expected = self.actions[step]
        force_error = float(np.max(np.abs(
            np.asarray(expected["force_public"]) - observation["observation.force"])))
        self.max_force_error = max(self.max_force_error, force_error)
        if force_error > 2e-4:
            raise ValueError(f"Force replay diverged at {step}: {force_error}")
        action = super().act(observation, task)
        if step in self.frame_steps:
            env = self.environment
            self.counts[step] = sum(
                env.privileged_cookie_in_target(index)
                for index in range(len(env._cookie_bodies)))
        return action


def collect(case):
    source = Path(case["source"])
    if digest(source / "native-report.json") != case["native_sha256"]:
        raise ValueError("Native diagnostic source changed")
    action_path = source / "frames/executed-actions.jsonl"
    if digest(action_path) != case["actions_sha256"]:
        raise ValueError("Diagnostic action sequence changed")
    actions = [json.loads(line) for line in action_path.read_text().splitlines()]
    if len(actions) != case["steps"]:
        raise ValueError("Diagnostic needs the complete original episode")
    frames = [json.loads(line) for line in
              (source / "frames/public-frames.jsonl").read_text().splitlines()]
    images = {row["step"]: source / "frames" / row["images"]["front"]
              for row in frames if 0 <= row["step"] < len(actions)}
    images.setdefault(len(actions) - 1, source / "last-front.jpg")
    benchmark = make_cookie_benchmark(
        case["task"], profile=case["profile"], protocol="course-v1",
        max_steps=len(actions))
    env = benchmark.create_env(render_cameras=False)
    replay = CountReplay(env, actions, set(images))
    try:
        benchmark.run_episode(replay, case["seed"], env=env)
    finally:
        env.close()
    if len(replay.rows) != len(actions) or len(replay.counts) != len(images):
        raise ValueError("Incomplete diagnostic replay")
    if replay.max_force_error != 0 or any(row["wrist_prefix_error"] != 0
                                         for row in replay.rows):
        raise ValueError("Cold diagnostic requires exact public trajectory agreement")
    rows = [{
        "input": {"front_rgb": str(image)},
        "label_offline": {"native_valid_target_count": replay.counts[step]},
        "metadata": {"split": "cold_diagnostic", "context": case["id"],
                     "task": case["task"], "profile": case["profile"],
                     "seed": case["seed"], "step": step,
                     "capacity": 20 if case["task"] == "2x10" else 10},
        "image_sha256": digest(image),
    } for step, image in sorted(images.items())]
    return {"case": case, "frames": len(rows), "samples": rows,
            "max_force_error": replay.max_force_error, "max_wrist_error": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.study / "plan.json").read_text())
    (args.study / "started.json").open("x").close()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(collect, case): case for case in plan["cases"]}
        for future in concurrent.futures.as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
                samples = result.pop("samples")
                (args.study / (case["id"] + ".samples.jsonl")).write_text(
                    "".join(json.dumps(row) + "\n" for row in samples))
                result["status"] = "complete"
            except Exception as error:
                result = {"case": case, "status": "failed", "error": repr(error)}
            results.append(result)
            (args.study / "progress.json").write_text(json.dumps(
                {"received": len(results), "expected": len(plan["cases"]),
                 "results": results}, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    complete = all(row["status"] == "complete" for row in results)
    if complete:
        rows = []
        for case in plan["cases"]:
            path = args.study / (case["id"] + ".samples.jsonl")
            rows.extend(json.loads(line) for line in path.read_text().splitlines())
        (args.study / "samples.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    summary = {"status": "complete" if complete else "incomplete", "contexts": len(results),
               "frames": sum(row.get("frames", 0) for row in results),
               "actor_integrated": False, "native_pass_samples": False, "GPU_used": False}
    (args.study / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
