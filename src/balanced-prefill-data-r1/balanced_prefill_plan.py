"""Stratify official reset seeds for offline labels; never imported by an actor."""

import copy
import random
from collections import Counter
from pathlib import Path

import numpy as np

SPLIT_COUNTS = {"train": 64, "validation": 16, "test": 16}


def initial_count(seed):
    """Predict attempt-zero official variable-prefill count for data stratification."""
    generator = np.random.default_rng(np.random.SeedSequence([seed, 0xA3C001]))
    return int(generator.integers(1, 10))


def build_plan(excluded, sampling_seed, split_counts=None):
    quotas = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    rng = random.Random(sampling_seed)
    used = set(excluded)
    cases = []
    for split, quota in quotas.items():
        counts = Counter()
        while any(counts[n] < quota for n in range(1, 10)):
            seed = rng.randrange(1_000_000_000, 2_000_000_000)
            if seed in used:
                continue
            count = initial_count(seed)
            if counts[count] >= quota:
                continue
            used.add(seed)
            counts[count] += 1
            cases.append({
                "id": f"{split}-count{count}-{seed}", "seed": seed, "split": split,
                "expected_count": count, "task": "variable-prefill", "profile": "basic",
            })
    plan = {
        "instruction": "Fill in the box", "protocol": "course-v1",
        "sampling_seed": sampling_seed, "split_counts_per_quantity": quotas,
        "cases": cases, "expected": len(cases), "workers": 4,
        "excluded_seeds": sorted(excluded), "minimum_free_gib": 20,
        "maximum_dataset_bytes": 1024**3, "pipeline_smoke": False,
        "purpose": "Initial public RGB with offline occupancy labels;not pass-rate evaluation",
        "layout_scope": "Official variable-prefill prefix layouts;unseen arbitrary masks not established",
        "gpu_required": True, "gpu_memory_mb": 2048,
    }
    validate_plan(plan)
    return plan


def make_smoke(plan):
    smoke = copy.deepcopy(plan)
    smoke["cases"] = [next(r for r in smoke["cases"]
                           if r["split"] == "train" and r["expected_count"] == count)
                      for count in [1, 4, 9]]
    smoke.update(expected=3, workers=1, pipeline_smoke=True,
                 gpu_required=False, cpu_thread_budget=3)
    return smoke


def validate_plan(plan):
    if (plan["instruction"] != "Fill in the box" or plan["protocol"] != "course-v1"
            or plan["workers"] not in (1, 2, 4, 8) or plan["minimum_free_gib"] != 20):
        raise ValueError("Unexpected data contract or resource settings")
    excluded = set(plan["excluded_seeds"])
    ids, seeds, counts = set(), set(), Counter()
    for row in plan["cases"]:
        if (Path(row["id"]).name != row["id"] or row["id"] in (".", "..")
                or row["id"] in ids or type(row["seed"]) is not int
                or row["seed"] in seeds or row["seed"] in excluded
                or row["task"] != "variable-prefill" or row["profile"] != "basic"
                or row["split"] not in SPLIT_COUNTS
                or row["expected_count"] != initial_count(row["seed"])):
            raise ValueError("Invalid, duplicate or contaminated data condition")
        ids.add(row["id"])
        seeds.add(row["seed"])
        counts[row["split"], row["expected_count"]] += 1
    if len(ids) != plan["expected"]:
        raise ValueError("Declared reset population differs")
    if plan["pipeline_smoke"]:
        if (plan["expected"] != 3 or plan["workers"] != 1
                or set(counts) != {("train", n) for n in [1, 4, 9]}):
            raise ValueError("Smoke requires three training-only count strata")
    else:
        quotas = plan["split_counts_per_quantity"]
        if (set(quotas) != set(SPLIT_COUNTS)
                or any(type(n) is not int or n <= 0 for n in quotas.values())
                or any(counts[s, n] != quota for s, quota in quotas.items()
                       for n in range(1, 10))):
            raise ValueError("Each quantity must have its full disjoint seed split")
