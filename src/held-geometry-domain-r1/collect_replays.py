"""Replay frozen development trajectories on CPU without rendering or policy calls."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run_episode_cases import write_json


def collect(case, study):
    source = Path(case["source"])
    digest = hashlib.sha256((source / "native-report.json").read_bytes()).hexdigest()
    if digest != case["native_sha256"]:
        raise ValueError("Native source changed: " + str(source))
    log = study / (case["id"] + ".log")
    command = [
        sys.executable, str(Path(__file__).with_name("collect_dense_geometry.py")),
        str(source), str(study / case["id"]), "--steps", str(case["steps"]),
    ]
    with log.open("x") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env=os.environ.copy(), check=False)
    report = {"case": case, "command": command, "returncode": result.returncode}
    summary = study / case["id"] / "summary.json"
    if summary.exists():
        value = json.loads(summary.read_text())
        report["replay"] = {key: value[key] for key in
                            ["steps", "max_wrist_error", "max_force_error"]}
    write_json(study / (case["id"] + ".receipt.json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.study / "plan.json").read_text())
    with (args.study / "started.json").open("x") as stream:
        json.dump({"pid": os.getpid(), "cases": len(plan["cases"])}, stream)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(collect, case, args.study) for case in plan["cases"]]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            write_json(args.study / "summary.json", {
                "status": "complete" if len(results) == len(plan["cases"]) else "running",
                "received": len(results), "expected": len(plan["cases"]), "results": results,
            })


if __name__ == "__main__":
    main()
