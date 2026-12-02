"""Require explicit course protocol, full horizon and matching quota in diagnostic CLI calls."""

import importlib
from pathlib import Path

import pytest


def case(quota=5):
    return {
        "id": f"two-boxes-123-quota{quota}",
        "task": "two-boxes",
        "profile": "basic",
        "seed": 123,
        "box_quota": quota,
        "policy": "multitarget_policy:make_candidate",
        "environment": {},
    }


def build(value):
    return importlib.import_module("run_two_box_quota_cases").build_command(
        value, Path("/example/case")
    )


@pytest.mark.parametrize("quota", [5, 10])
def test_quota_and_course_protocol_are_explicit(quota):
    command = build(case(quota))
    for flag, value in (
        ("--protocol", "course-v1"),
        ("--box-quota", str(quota)),
        ("--max-steps", "6000"),
        ("--episodes", "1"),
        ("--workers", "1"),
        ("--seed-start", "123"),
    ):
        assert command[command.index(flag) + 1] == value


@pytest.mark.parametrize("change", ["task", "quota", "profile", "environment"])
def test_changed_diagnostic_contract_is_rejected(change):
    value = case()
    if change == "task":
        value["task"] = "2x5"
    elif change == "quota":
        value["box_quota"] = 7
    elif change == "profile":
        value["profile"] = "advanced"
    else:
        value["environment"] = {"A3_POLICY_MAX_STEPS": "1"}
    with pytest.raises(ValueError):
        build(value)
