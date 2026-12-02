"""Reject forged schedules and evaluator metadata in the fresh full100 declaration."""

import copy

import pytest
from a3_dual_arm_sim.workflows.course_benchmark_cli import (
    _source_hashes,
    build_course_schedule,
)
from prepare_combined_public_full100 import FACTORY, validate_population


def plan():
    schedule, _, _ = build_course_schedule(standard_profile="basic")
    seeds = list(range(1000, 1010))
    return {
        "schedule": schedule, "simulator_source_sha256": _source_hashes(),
        "seeds": seeds, "excluded_seeds": [], "expected": 100, "instruction": "Fill in the box",
        "cases": [{"id": f"{row['task']}-{seed}", "task": row["task"], "group": row["group"],
                   "profile": "basic", "seed": seed, "role": "candidate",
                   "policy": FACTORY, "environment": {}}
                  for row in schedule for seed in seeds[:row["episodes"]]],
    }


def test_actual_authoritative_population_passes():
    validate_population(plan())


def test_replacing_schedule_and_cases_cannot_fake_full_coverage():
    value = copy.deepcopy(plan())
    task = value["schedule"][0]["task"]
    value["schedule"][0]["task"] = "invented-easier-task"
    for case in value["cases"]:
        if case["task"] == task:
            case["task"] = "invented-easier-task"
    with pytest.raises(ValueError, match="Authoritative"):
        validate_population(value)


def test_actor_environment_cannot_receive_an_evaluation_task_id():
    value = plan()
    value["cases"][0]["environment"] = {"TASK_ID": "small"}
    with pytest.raises(ValueError, match="public input"):
        validate_population(value)
