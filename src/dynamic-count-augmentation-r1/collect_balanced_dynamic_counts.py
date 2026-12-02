"""Collect seed-separated dynamic count supervision with independent source inventory."""

import argparse
import io
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_public_process import read_preserved_bytes
from collect_dynamic_count_pilot import Collected, Collector
from native_case_closure import digest
from prepare_joint_full100_pair import prior_seeds

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/2026-11-29-balanced-dynamic-counts-r1"


def safe_pose_bank(split):
    rows = json.loads((ROOT / "experiments/2026-11-28-progress-count-full100-r1/corpus.json").read_text())["rows"]
    bank, cache = {}, {}
    for task in ["2x5", "2x10"]:
        bank[task] = {}
        for name, center in [("target", [.095, .10]), ("source", [.17, .31])]:
            for row in rows:
                m = row["metadata"]
                if (m["split"] != split or m["task"] != task or m["domain"] != "native-retained"
                        or row["offline_labels"]["contained"][0] <= 0):
                    continue
                path = Path(row["public_inputs"]["front"]).parent / "public-frames.jsonl"
                if path not in cache:
                    cache[path] = {r["step"]: r for r in map(
                        json.loads, read_preserved_bytes(path).decode().splitlines())}
                record = cache[path][m["frame_step"]]
                xyz = np.asarray(record["observation.eef_pose"][:3])
                if xyz[2] < .80 or np.linalg.norm(xyz[:2] - center) > .10:
                    continue
                previous = bank[task].get(name)
                if previous is not None and previous["eef_pose"][2] >= xyz[2]:
                    continue
                bank[task][name] = {
                    "state": record["observation.state"], "eef_pose": record["observation.eef_pose"],
                    "source_path": str(path), "source_sha256": digest(path),
                    "source_seed": m["seed"], "source_split": split, "frame_step": m["frame_step"]}
            if name not in bank[task]:
                raise ValueError(f"No public hover {split}/{task}/{name} pose")
    return bank


def prepare():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    banks = {split: safe_pose_bank(split) for split in ["train", "validation"]}
    excluded = prior_seeds()
    rng = np.random.default_rng(2026112908)
    seeds = []
    while len(seeds) < 10:
        seed = int(rng.integers(1_000_000_000, 2_000_000_000))
        if seed not in excluded and seed not in seeds:
            seeds.append(seed)
    cases = [{"id": f"{task}-{seed}-{split}", "task": task, "seed": seed, "split": split,
              "poses": banks[split][task], "expected_pairs": 33 if task == "2x5" else 63}
             for index, seed in enumerate(seeds)
             for split in ["train" if index < 8 else "validation"] for task in ["2x5", "2x10"]]
    OUTPUT.mkdir()
    plan = {"scope": "Offline counterfactual contained/valid/source labels;no native policy samples",
            "expected": 20, "expected_pairs": 960, "workers": 4, "cases": cases,
            "seed_splits": {str(seed): "train" if index < 8 else "validation"
                            for index, seed in enumerate(seeds)},
            "excluded_seeds": sorted(excluded), "minimum_free_gib": 20,
            "maximum_new_mib": 128, "per_case_maximum_mib": 8,
            "renderer": "Verified CPU Mesa EGL,llvmpipe;noGPU",
            "public_pose_selection": "Highest recorded wrist in each target/source neighborhood,atleast.80m;all target labels must remain valid/non-contact",
            "source_inventory": "Uniform10..60 independently of target count;random slots and source IDs",
            "input_contract": "Only front/left-wrist RGB enters future models;physical labels and metadata separate",
            "native_evaluation_samples_added": 0}
    (OUTPUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    references = {Path(__file__).resolve(), Path(__file__).parent / "collect_dynamic_count_pilot.py",
                  OUTPUT / "plan.json", ROOT / "experiments/2026-11-28-progress-count-full100-r1/corpus.json"}
    references.update(Path(pose["source_path"]) for case in cases for pose in case["poses"].values())
    (OUTPUT / "inputs.sha256").write_text("".join(
        digest(path) + "  " + str(path) + "\n" for path in sorted(references)))
    print(json.dumps({"prepared": str(OUTPUT), "contexts": 20, "pairs": 960, "seed_splits": plan["seed_splits"]}))


def collect(case):
    folder = OUTPUT / case["id"]
    receipt = folder / "receipt.json"
    if receipt.exists():
        row = json.loads(receipt.read_text())
        if row["status"] != "complete" or digest(folder / "samples.jsonl") != row["samples_sha256"]:
            raise ValueError("Existing context is incomplete or changed;register a continuation")
        return row
    if shutil.disk_usage("/data1").free < 20 * 1024**3 + 8 * 1024**2:
        return {**case, "status": "deferred_disk_floor", "pairs": 0}
    folder.mkdir(exist_ok=False)
    benchmark = make_cookie_benchmark(case["task"], profile="basic", protocol="course-v1", max_steps=1)
    env = benchmark.create_env(render_cameras=False)
    collector = Collector(env, folder, case["task"], case["seed"], case["poses"], io.StringIO())
    try:
        try:
            benchmark.run_episode(collector, case["seed"], env=env)
        except Collected:
            pass
    finally:
        if collector.renderer is not None:
            collector.renderer.close()
        env.close()
    if len(collector.rows) != case["expected_pairs"]:
        raise ValueError("Context count coverage changed")
    for row in collector.rows:
        if row["offline_labels"]["valid"] != row["offline_labels"]["contained"]:
            raise ValueError("Safe public pose still contacts/invalidates a target;do not use this context")
        row["metadata"].update(split=case["split"], context=case["id"],
                               domain="balanced-forward-only-public-pose")
    samples = folder / "samples.jsonl"
    samples.write_text("".join(json.dumps(row) + "\n" for row in collector.rows))
    size = sum(path.stat().st_size for path in folder.iterdir() if path.is_file())
    if size > 8 * 1024**2:
        raise ValueError("Context output exceeds8MiB")
    result = {**case, "status": "complete", "pairs": len(collector.rows), "bytes": size,
              "samples_sha256": digest(samples)}
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def run(preflight=False):
    plan = json.loads((OUTPUT / "plan.json").read_text())
    if preflight:
        print(json.dumps(collect(plan["cases"][0])))
        return
    if (OUTPUT / "summary.json").exists():
        raise FileExistsError("Preserve existing collection receipts")
    results = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(collect, case): case for case in plan["cases"]}
        for future in as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
            except (OSError, ValueError, RuntimeError) as error:
                result = {**case, "status": "execution_error", "error": str(error), "pairs": 0}
            results.append(result)
            summary = {"status": "running" if len(results) < len(plan["cases"]) else "complete",
                       "received": len(results), "expected": len(plan["cases"]), "results": results,
                       "complete": sum(row["status"] == "complete" for row in results),
                       "pairs": sum(row["pairs"] for row in results),
                       "native_evaluation_samples_added": 0}
            (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps({"id": case["id"], "status": result["status"], "pairs": result["pairs"]}), flush=True)
    if summary["complete"] != 20 or summary["pairs"] != 960:
        raise SystemExit("Collection incomplete;no training dataset admitted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "preflight", "run"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        run(preflight=action == "preflight")
