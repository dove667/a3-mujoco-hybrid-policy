"""Collect fresh prefill-count images in bounded blocks with fold isolation."""

import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path

import collect_capacity_resets as parent

SPLITS = {"train", "validation", "test"}


def validate_plan(plan):
    if plan["instruction"] != "Fill in the box" or plan["workers"] not in range(1, 9):
        raise ValueError("Unexpected instruction or worker count")
    folds = {}
    seen = set()
    ids = set()
    excluded = set(plan["excluded_seeds"])
    total = 0
    for case in plan["cases"]:
        if Path(case["id"]).name != case["id"] or case["id"] in ids:
            raise ValueError("Duplicate or unsafe block identifier")
        ids.add(case["id"])
        if case["profile"] != "basic" or not 1 <= len(case["seeds"]) <= 32:
            raise ValueError("Require bounded basic reset blocks")
        for split, seed in case["seeds"]:
            if split not in SPLITS or type(seed) is not int or seed in excluded:
                raise ValueError("Invalid split or previously used seed")
            if folds.setdefault(seed, split) != split:
                raise ValueError("Seed crosses folds")
            identity = case["task"], seed
            if identity in seen:
                raise ValueError("Duplicate physical condition")
            seen.add(identity)
            total += 1
    if total != plan["expected"] or set(folds.values()) != SPLITS:
        raise ValueError("Missing population or fold")


class FloorCapture(parent.ResetCapture):
    def act(self, observation, task=""):
        if shutil.disk_usage("/data1").free < 52 * 1024**3:
            raise RuntimeError("New image admission below52GiB")
        return super().act(observation, task)


def collect(case, output):
    if shutil.disk_usage("/data1").free < 52 * 1024**3:
        raise RuntimeError("New block admission below52GiB")
    parent.ResetCapture = FloorCapture
    return parent.collect_group(case, case["seeds"], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    plan = json.loads((output / "plan.json").read_text())
    validate_plan(plan)
    if (output / "episodes.jsonl").exists():
        raise FileExistsError("Preserve original collection")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=plan["workers"]) as pool:
        jobs = [pool.submit(collect, case, output) for case in plan["cases"]]
        for job in concurrent.futures.as_completed(jobs):
            rows.extend(job.result())
            temporary = output / "episodes.pending"
            temporary.write_text(
                "".join(
                    json.dumps(r) + "\n"
                    for r in sorted(rows, key=lambda r: (r["group"], r["seed"]))
                )
            )
            temporary.replace(output / "episodes.jsonl")
            parent.write_json(
                output / "summary.json",
                dict(
                    status="complete" if len(rows) == plan["expected"] else "running",
                    received=len(rows),
                    expected=plan["expected"],
                    complete=sum(r["status"] == "complete" for r in rows),
                    reset_errors=sum(r["status"] != "complete" for r in rows),
                    native_evaluation_samples_added=0,
                ),
            )
            print(
                json.dumps({"received": len(rows), "expected": plan["expected"]}),
                flush=True,
            )


if __name__ == "__main__":
    main()
