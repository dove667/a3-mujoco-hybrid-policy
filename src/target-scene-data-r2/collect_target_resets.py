"""Collect preregistered public reset images with offline scene labels."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil

from collect_capacity_resets import collect_group, write_json


def validate_plan(plan):
    seeds = plan["seeds"]
    values = [item[1] for item in seeds]
    if (len(seeds) != 64 or len(set(values)) != 64
            or any(type(seed) is not int for seed in values)
            or {split: sum(s == split for s, _ in seeds)
                for split in ("train", "validation", "test")}
            != {"train": 52, "validation": 6, "test": 6}):
        raise ValueError("Require64 disjoint seeds with52/6/6 split")
    groups = plan["groups"]
    if (not groups or len({c["id"] for c in groups}) != len(groups)
            or any(c["profile"] != "basic" for c in groups)
            or plan["expected"] != len(groups) * len(seeds)):
        raise ValueError("Require every registered basic group exactly once")


def collect(case, seeds, output):
    if shutil.disk_usage(output).free < 52 * 1024**3:
        raise RuntimeError("Data disk below52GiB admission floor")
    return collect_group(case, seeds, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    plan = json.loads((output / "plan.json").read_text())
    validate_plan(plan)
    if (output / "episodes.jsonl").exists():
        raise FileExistsError("Preserve prior collection")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(collect, case, plan["seeds"], output)
                for case in plan["groups"]]
        for job in concurrent.futures.as_completed(jobs):
            rows.extend(job.result())
            with (output / "episodes.jsonl").open("w") as stream:
                for row in sorted(rows, key=lambda r: (r["group"], r["seed"])):
                    stream.write(json.dumps(row) + "\n")
            summary = {
                "status": "complete" if len(rows) == plan["expected"] else "running",
                "received": len(rows), "expected": plan["expected"],
                "complete": sum(r["status"] == "complete" for r in rows),
                "reset_errors": sum(r["status"] != "complete" for r in rows),
                "native_evaluation_samples_added": 0,
            }
            write_json(output / "summary.json", summary)
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
