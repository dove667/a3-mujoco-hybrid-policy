"""Keep complete public mixture, fresh seeds and physically full dual targets."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest
from prepare_consistent_rim_full100 import build_rim_plan, validate_rim_population

ROOT = Path(__file__).resolve().parents[1]


def plan():
    source = json.loads((ROOT / "experiments/2026-11-29-combined-public-full100-r1/plan.json").read_text())
    return build_rim_plan(source, set(source["seeds"]), 2026112963)


def test_full_public_population_preserves_all_tasks_and_physical_dual_contract():
    value = plan()
    validate_rim_population(value)
    assert len(value["cases"]) == 100
    assert Counter(c["group"] for c in value["cases"]) == {"standard": 20, "expanded": 60, "bonus": 20}
    assert sum(c["task"] == "two-boxes" for c in value["cases"]) == 5
    assert all(c["box_quota"] == 10 for c in value["cases"] if c["task"] == "two-boxes")
    assert not set(value["seeds"]) & set(value["excluded_seeds"])


@pytest.mark.parametrize("fault", ["quota5", "other_quota", "factory", "profile", "actor_hint", "missing", "budget"])
def test_changed_scoring_observations_or_population_is_rejected(fault):
    value = copy.deepcopy(plan())
    dual = next(c for c in value["cases"] if c["task"] == "two-boxes")
    nondual = next(c for c in value["cases"] if c["task"] != "two-boxes")
    if fault == "quota5":
        dual["box_quota"] = 5
    elif fault == "other_quota":
        nondual["box_quota"] = 10
    elif fault == "factory":
        nondual["policy"] = "another:factory"
    elif fault == "profile":
        nondual["profile"] = "advanced"
    elif fault == "actor_hint":
        nondual["environment"] = {"TASK_ID": "20"}
    elif fault == "missing":
        value["cases"].pop()
    else:
        value["native_budgets"]["large"] = 1000
    with pytest.raises(ValueError):
        validate_rim_population(value)
