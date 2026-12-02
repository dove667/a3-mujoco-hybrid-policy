"""Validate arbitrary paired cohorts while retaining all seeds and native quotas."""

import pytest


def population():
    return [
        dict(
            id=f"{seed}-{role}",
            seed=seed,
            role=role,
            task="two-boxes",
            profile="basic",
            box_quota=10,
            environment={},
            policy="public_dual_geometry_policy:make_" + role,
        )
        for seed in range(20)
        for role in ["control", "candidate"]
    ]


def validate(values, expected=40):
    from run_declared_quota_pairs import validate_population

    return validate_population(values, expected, "public_dual_geometry_policy")


def test_twenty_complete_pairs_are_accepted():
    validate(population())


@pytest.mark.parametrize("change", ["drop", "duplicate", "unpaired", "actor"])
def test_bad_cohort_is_rejected_before_execution(change):
    values = population()
    if change == "drop":
        values.pop()
    if change == "duplicate":
        values[-1]["id"] = values[0]["id"]
    if change == "unpaired":
        values[-1]["seed"] = 21
    if change == "actor":
        values[-1]["policy"] = "other_policy:make_candidate"
    with pytest.raises(ValueError):
        validate(values)
