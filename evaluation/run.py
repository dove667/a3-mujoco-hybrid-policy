"""Replay the frozen A3 policy under the native course-v1 benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FACTORY = "integrated_development_recovery:make_candidate"
SIMULATOR_REVISION = "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"


def policy_environment():
    environment = os.environ.copy()
    for name in ("A3_POLICY_MAX_STEPS", "A3_POLICY_TRACE_DIR", "A3_PUBLIC_FRAME_DIR"):
        environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(str(ROOT / path) for path in ("src/policy", "src/runtime"))
    environment["PYTHONNOUSERSITE"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["A3_RL_STOCHASTIC"] = "0"

    # The controller constructor still accepts a checkpoint argument. The
    # release has no ACT action head, so an attempted read must fail visibly.
    environment["A3_ACT_CHECKPOINT"] = str(ROOT / "models/act-disabled.pt")
    for line in (ROOT / "models/SHA256SUMS").read_text().splitlines():
        expected, relative_path = line.split()
        weight = ROOT / relative_path
        with weight.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Model checksum mismatch: {relative_path}")
        environment[f"A3_{weight.stem.upper()}_WEIGHTS"] = str(weight)
    return environment


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def evaluate(case, simulator, output, environment):
    task, seed = case["task"], case["seed"]
    directory = output / f"{task}-{seed}"
    directory.mkdir()
    report = directory / "native-report.json"
    command = [
        sys.executable, "-u", str(ROOT / "evaluation/native.py"),
        "--protocol", "course-v1", "--task", task, "--profile", "basic",
        "--policy", FACTORY, "--episodes", "1", "--seed-start", str(seed),
        "--workers", "1", "--output", str(report),
    ]
    if task == "two-boxes":
        command.extend(("--box-quota", "10", "--max-steps", "6000"))
    with (directory / "run.log").open("w") as log:
        process = subprocess.run(
            command, cwd=simulator, env={**environment, "A3_PUBLIC_FRAME_DIR": str(directory / "frames")},
            stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    result = {**case, "status": "execution_error", "success": False, "returncode": process.returncode}
    if process.returncode != 0:
        return result
    try:
        episode, = json.loads(report.read_text())["episodes"]
        if type(episode["success"]) is not bool or episode["seed"] != seed:
            raise ValueError("Native receipt does not match the registered episode")
        if task == "two-boxes" and episode["max_score"] != 20:
            raise ValueError("Expected a ten-cookie quota per box")
        result.update(
            {key: episode[key] for key in ("success", "score", "max_score", "steps", "failure_reason")},
            status="complete",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for receipts")
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--case", nargs=2, metavar=("TASK", "SEED"))
    cases.add_argument("--roster", type=Path, help="JSON list of task and seed records")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    if arguments.case:
        task, seed = arguments.case
        roster = [{"task": task, "seed": int(seed)}]
    else:
        roster = json.loads(arguments.roster.read_text())
    keys = set()
    for case in roster:
        task, seed = case["task"], case["seed"]
        if not task or any(not (char.isascii() and (char.isalnum() or char == "-")) for char in task):
            parser.error(f"Invalid task name: {task!r}")
        if type(seed) is not int or not 0 <= seed < 2**32 or (task, seed) in keys:
            parser.error(f"Invalid or repeated seed for {task}: {seed!r}")
        keys.add((task, seed))
    if not roster:
        parser.error("The roster must contain at least one case")

    simulator = arguments.simulator.resolve()
    revision = subprocess.check_output(["git", "-C", str(simulator), "rev-parse", "HEAD"], text=True).strip()
    if revision != SIMULATOR_REVISION:
        parser.error(f"Expected simulator revision {SIMULATOR_REVISION}, found {revision}")

    environment = policy_environment()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_report(output / "plan.json", {"policy": FACTORY, "simulator": revision, "cases": roster})
    with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        futures = [executor.submit(evaluate, case, simulator, output, environment) for case in roster]
        results = [future.result() for future in futures]
    passes = sum(result["success"] for result in results)
    errors = sum(result["status"] == "execution_error" for result in results)
    write_report(output / "summary.json", {
        "episodes": len(results), "passes": passes, "pass_rate": passes / len(results),
        "technical_errors": errors, "results": results,
    })
    print(f"{passes}/{len(results)} passed, {errors} technical errors")
    return int(passes != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
