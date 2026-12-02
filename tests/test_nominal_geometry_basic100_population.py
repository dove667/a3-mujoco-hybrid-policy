"""Reject dropped worlds, seed reuse and actor substitutions in complete unified evaluation."""

import copy

import pytest
from prepare_nominal_geometry_basic100 import validate_population


def plan():
    schedule = [
        {"task": f"task{i}", "group": "expanded", "episodes": 10} for i in range(10)
    ]
    return {
        "seeds": list(range(10)),
        "excluded_seeds": [100],
        "expected": 100,
        "instruction": "Fill in the box",
        "schedule": schedule,
        "cases": [
            {
                "task": row["task"],
                "group": row["group"],
                "seed": seed,
                "role": "candidate",
                "policy": "public_dual_geometry_policy:make_candidate",
                "profile": "basic",
                "environment": {},
            }
            for row in schedule
            for seed in range(10)
        ],
    }


def test_all_cases_accepted():
    assert len(validate_population(plan())) == 100


@pytest.mark.parametrize("change", ["missing", "duplicate", "old_seed", "actor"])
def test_invalid_population_rejected(change):
    value = copy.deepcopy(plan())
    if change == "missing":
        value["cases"].pop()
    elif change == "duplicate":
        value["cases"][-1] = value["cases"][0]
    elif change == "old_seed":
        value["excluded_seeds"].append(0)
    else:
        value["cases"][0]["policy"] = "other:actor"
    with pytest.raises(ValueError):
        validate_population(value)
