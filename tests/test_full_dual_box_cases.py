"""Check physical-full quotas and storage deferral before launching native physics."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import run_full_dual_box_cases as runner


def case():
    return {"id": "two-boxes-123-candidate", "task": "two-boxes", "profile": "basic",
            "seed": 123, "box_quota": 10, "environment": {},
            "policy": "joint_payload_spacing_policy:make_candidate", "role": "candidate"}


def test_full_quota_and_native_horizon_stay_outside_actor_environment():
    row = case()
    command = runner.build_command(row, Path("/example"))
    assert command[command.index("--box-quota") + 1] == "10"
    assert command[command.index("--max-steps") + 1] == "6000"
    assert row["environment"] == {}


def test_floor20_defers_before_creating_a_physics_process(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=20 * 1024**3 - 1))
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *args, **kwargs: pytest.fail("Physics started below disk floor"))
    result = runner.evaluate(case(), tmp_path)
    assert result["status"] == "deferred_disk_floor"
    assert (tmp_path / case()["id"] / "receipt.json").is_file()


@pytest.mark.parametrize("change", ["quota", "duplicates", "storage", "workers"])
def test_registered_population_changes_are_rejected(change):
    plan = {"cases": [case()], "expected": 1, "minimum_free_gib": 20, "workers": 8}
    if change == "quota":
        plan["cases"][0]["box_quota"] = 5
    elif change == "duplicates":
        plan["cases"].append(case())
        plan["expected"] = 2
    elif change == "storage":
        plan["minimum_free_gib"] = 52
    else:
        plan["workers"] = 4
    with pytest.raises(ValueError):
        runner.validate_cases(plan)
