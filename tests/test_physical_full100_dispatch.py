"""Prevent a full-box cohort from silently using the legacy half-box dual quota."""

from pathlib import Path

import pytest
import run_physical_full100 as runner


@pytest.mark.parametrize("task", ["2x5", "2x10", "variable-prefill"])
def test_other_tasks_keep_the_original_native_evaluator(task, monkeypatch):
    monkeypatch.setattr(runner.standard, "evaluate", lambda c, p: ("native", c, p))
    case = {"task": task}
    result = runner.evaluate_physical_case(case, Path("/example"))
    assert result == ("native", case, Path("/example"))


def test_dual_task_goes_to_full_quota_evaluator(monkeypatch):
    monkeypatch.setattr(runner.strict, "evaluate", lambda c, p: ("physical20", c))
    case = {"task": "two-boxes", "box_quota": 10}
    assert runner.evaluate_physical_case(case, Path("/example")) == ("physical20", case)


def test_legacy_half_box_quota_is_rejected():
    with pytest.raises(ValueError, match="quota10"):
        runner.evaluate_physical_case({"task": "two-boxes", "box_quota": 5}, Path("/example"))
