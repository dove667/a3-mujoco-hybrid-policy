"""Keep all quota, role and bypass cases in the sixteen-case paired diagnostic."""

import copy

import pytest


def cases():
    return [
        dict(
            id=f"{s}-{q}-{r}",
            seed=s,
            box_quota=q,
            role=r,
            policy="column_clearance_policy:make_" + r,
            task="two-boxes",
            profile="basic",
            environment={},
        )
        for s in range(4)
        for q in (5, 10)
        for r in ("control", "candidate")
    ]


def validate(value):
    from run_column_clearance_cases import validate_cases

    return validate_cases(value)


def test_all_roles_quotas_and_four_seeds_are_valid():
    validate(cases())


@pytest.mark.parametrize("change", ["missing", "duplicate", "role", "quota"])
def test_incomplete_or_changed_population_is_rejected(change):
    values = copy.deepcopy(cases())
    if change == "missing":
        values.pop()
    if change == "duplicate":
        values[-1]["id"] = values[0]["id"]
    if change == "role":
        values[-1]["role"] = "control"
    if change == "quota":
        values[-1]["box_quota"] = 7
    with pytest.raises(ValueError):
        validate(values)
