"""Keep all paired quotas when selecting the new actor module."""

import pytest

from run_paired_quota_cases_r2 import validate_cases
from test_column_clearance_population import cases


def test_geometry_actor_module_uses_all_sixteen_conditions():
    population = cases()
    for case in population:
        case["policy"] = "public_dual_geometry_policy:make_" + case["role"]
    validate_cases(population, "public_dual_geometry_policy")


def test_mixed_actor_factory_is_rejected_before_submitting():
    population = cases()
    with pytest.raises(ValueError, match="Actor role changed"):
        validate_cases(population, "public_dual_geometry_policy")
