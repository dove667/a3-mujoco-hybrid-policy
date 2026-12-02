"""Reject incomplete mixtures and leakage in the new paired full benchmark."""

import copy

import pytest
from prepare_joint_full100_pair import POLICIES, validate_design


def fixture():
    schedule = ([{"task": f"standard{i}", "group": "standard", "episodes": 10} for i in range(2)]
                + [{"task": f"expanded{i}", "group": "expanded", "episodes": 5} for i in range(12)]
                + [{"task": f"bonus{i}", "group": "bonus", "episodes": 5} for i in range(4)])
    seeds = list(range(1000, 1010))
    return {
        "instruction": "Fill in the box", "schedule": schedule, "seeds": seeds,
        "excluded_seeds": [999], "cases": [
            {"task": row["task"], "group": row["group"], "seed": seed, "role": role,
             "policy": policy, "profile": "basic", "environment": {}}
            for row in schedule for seed in seeds[:row["episodes"]]
            for role, policy in POLICIES.items()
        ],
    }


def test_complete_paired_population_is_accepted():
    validate_design(fixture())


@pytest.mark.parametrize("change", ["missing", "duplicate", "old_seed", "profile", "actor", "environment", "group"])
def test_changed_contract_is_rejected(change):
    plan = copy.deepcopy(fixture())
    if change == "missing":
        plan["cases"].pop()
    elif change == "duplicate":
        plan["cases"][-1] = plan["cases"][0]
    elif change == "old_seed":
        plan["excluded_seeds"].append(plan["seeds"][0])
    elif change == "profile":
        plan["cases"][0]["profile"] = "advanced"
    elif change == "actor":
        plan["cases"][0]["policy"] = "other:actor"
    elif change == "environment":
        plan["cases"][0]["environment"] = {"task_id": "wrong"}
    else:
        plan["cases"][0]["group"] = "bonus"
    with pytest.raises(ValueError):
        validate_design(plan)
