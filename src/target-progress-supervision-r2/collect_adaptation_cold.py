"""Collect all preregistered cold parent trajectories as their native cases close."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time

from collect_cold_count_diagnostics import CountReplay
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_case(case):
    source = Path(case["source"])
    native_path = source / "native-report.json"
    actions_path = source / "frames/executed-actions.jsonl"
    if (
        digest(native_path) != case["native_sha256"]
        or digest(actions_path) != case["actions_sha256"]
    ):
        raise ValueError("Cold source changed before replay")
    native = json.loads(native_path.read_text())["episodes"][0]
    actions = [json.loads(line) for line in actions_path.read_text().splitlines()]
    if len(actions) != native["steps"]:
        raise ValueError("Expected a complete sealed native trajectory")
    frames = [
        json.loads(line)
        for line in (source / "frames/public-frames.jsonl").read_text().splitlines()
    ]
    images = {row["step"]: source / "frames" / row["images"]["front"] for row in frames}
    images.setdefault(len(actions) - 1, source / "last-front.jpg")
    benchmark = make_cookie_benchmark(
        case["task"],
        profile=case["profile"],
        protocol="course-v1",
        max_steps=len(actions),
    )
    env = benchmark.create_env(render_cameras=False)
    replay = CountReplay(env, actions, set(images))
    try:
        result = benchmark.run_episode(replay, case["seed"], env=env)
    finally:
        env.close()
    if (
        len(replay.rows) != len(actions)
        or len(replay.counts) != len(images)
        or replay.max_force_error != 0
        or any(row["wrist_prefix_error"] != 0 for row in replay.rows)
        or result.score != native["score"]
        or result.success != native["success"]
    ):
        raise ValueError(
            "Cold replay differs from sealed native motion, contacts or final outcome"
        )
    if (
        digest(native_path) != case["native_sha256"]
        or digest(actions_path) != case["actions_sha256"]
    ):
        raise ValueError("Sealed native source changed during replay")
    rows = [
        {
            "input": {"front_rgb": str(image)},
            "label_offline": {"native_valid_target_count": replay.counts[step]},
            "metadata": {
                "split": "cold_diagnostic",
                "context": case["id"],
                "task": case["task"],
                "profile": case["profile"],
                "seed": case["seed"],
                "step": step,
                "capacity": native["max_score"],
                "label_timing": "before action t",
            },
            "image_sha256": digest(image),
        }
        for step, image in sorted(images.items())
    ]
    return {
        "case": case,
        "frames": len(rows),
        "samples": rows,
        "max_force_error": 0,
        "max_wrist_error": 0,
        "source_score": native["score"],
        "replayed_score": result.score,
        "source_pass": native["success"],
        "replayed_pass": result.success,
    }


def prepare_source(case, source_root):
    folder = source_root / case["id"]
    receipt = folder / "receipt.json"
    if not receipt.exists():
        return None
    result = json.loads(receipt.read_text())
    if result["status"] != "complete" or result["returncode"] != 0:
        return None
    native_path = folder / "native-report.json"
    native = json.loads(native_path.read_text())
    run, episode = native["run"], native["episodes"][0]
    if (
        len(native["episodes"]) != 1
        or episode["seed"] != case["seed"]
        or run["protocol"] != "course-v1"
        or run["workers"] != 1
        or run["episodes"] != 1
        or run["max_steps"] != (12000 if case["task"].startswith("2x10") else 6000)
        or run["git_commit"] != "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
        or run["protocol_sources_changed_during_run"]
    ):
        raise ValueError("Cold source protocol differs")
    return {
        **case,
        "source": str(folder),
        "steps": episode["steps"],
        "native_sha256": digest(native_path),
        "actions_sha256": digest(folder / "frames/executed-actions.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptation_study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous cold collection")
    config = json.loads((args.adaptation_study / "config.json").read_text())
    cold = config["cold_count_diagnostic"]
    cases = cold["cases"]
    if len(cases) != 10 or len({row["seed"] for row in cases}) != 10:
        raise ValueError("Expected all ten fixed independent initial contexts")
    args.output.mkdir()
    (args.output / "plan.json").write_text(json.dumps(cold, indent=2) + "\n")
    pending = {case["id"]: case for case in cases}
    futures, results = {}, []

    def save_progress():
        (args.output / "progress.json").write_text(
            json.dumps(
                {
                    "received": len(results),
                    "expected": len(cases),
                    "pending_source_cases": list(pending),
                    "in_replay": [row["id"] for row in futures.values()],
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        while pending or futures:
            for identity, case in list(pending.items()):
                if len(futures) >= 2:
                    break
                source = prepare_source(case, Path(cold["study"]))
                if source is None:
                    continue
                future = pool.submit(collect_case, source)
                futures[future] = source
                del pending[identity]
            if not futures:
                save_progress()
                if pending and (Path(cold["study"]) / "status").exists():
                    print(
                        json.dumps(
                            {"status": "incomplete_source", "pending": list(pending)}
                        ),
                        flush=True,
                    )
                    break
                time.sleep(15)
                continue
            done, _ = concurrent.futures.wait(
                futures, timeout=15, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                case = futures.pop(future)
                try:
                    result = future.result()
                    samples = result.pop("samples")
                    (args.output / (case["id"] + ".samples.jsonl")).write_text(
                        "".join(json.dumps(row) + "\n" for row in samples)
                    )
                    result["status"] = "complete"
                except Exception as error:
                    result = {"case": case, "status": "failed", "error": repr(error)}
                results.append(result)
                print(json.dumps(result), flush=True)
            save_progress()
    complete = len(results) == 10 and all(r["status"] == "complete" for r in results)
    if complete:
        rows = []
        for case in cases:
            rows.extend(
                json.loads(line)
                for line in (args.output / (case["id"] + ".samples.jsonl"))
                .read_text()
                .splitlines()
            )
        (args.output / "samples.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete" if complete else "incomplete",
                "contexts": len(results),
                "frames": sum(r.get("frames", 0) for r in results),
                "native_evaluation_samples_added": 0,
                "GPU_used": False,
                "actor_integrated": False,
            },
            indent=2,
        )
        + "\n"
    )
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
