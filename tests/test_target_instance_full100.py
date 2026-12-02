"""Require complete fresh task coverage for the unchanged instance fallback actor."""

import copy

import pytest
from prepare_target_instance_full100 import FACTORY, validate_population


def plan():
    # Two standard tasks10each,six small/sixlarge expansions5each,four bonuses5each.
    schedule = ([{"task": task, "group": "standard", "episodes": 10} for task in ["2x5", "2x10"]]
                + [{"task": f"expanded-{i}", "group": "expanded", "episodes": 5} for i in range(12)]
                + [{"task": f"bonus-{i}", "group": "bonus", "episodes": 5} for i in range(4)])
    seeds = list(range(100, 110))
    return {"expected": 100, "seeds": seeds, "excluded_seeds": [999],
            "instruction": "Fill in the box", "schedule": schedule,
            "cases": [{"id": f"{row['task']}-{seed}", "task": row["task"],
                       "group": row["group"], "seed": seed, "policy": FACTORY,
                       "role": "candidate", "profile": "basic", "environment": {}}
                      for row in schedule for seed in seeds[:row["episodes"]]]}


def test_complete_population_is_accepted_without_mutation():
    value = plan()
    original = copy.deepcopy(value)
    validate_population(value)
    assert value == original


@pytest.mark.parametrize("change", ["missing", "duplicate", "seed", "actor", "profile", "quota_input"])
def test_narrowed_or_changed_cohort_is_rejected(change):
    value = plan()
    if change == "missing":
        value["cases"].pop()
    elif change == "duplicate":
        value["cases"][-1] = copy.deepcopy(value["cases"][0])
    elif change == "seed":
        value["excluded_seeds"].append(value["seeds"][0])
    elif change == "actor":
        value["cases"][0]["policy"] = "other:make_candidate"
    elif change == "profile":
        value["cases"][0]["profile"] = "advanced"
    else:
        value["cases"][0]["environment"] = {"A3_BOX_QUOTA": "5"}
    with pytest.raises(ValueError):
        validate_population(value)
