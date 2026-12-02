"""Verify that the new runner actually applies20GiB before native evaluation."""

from types import SimpleNamespace

import run_guarded_native_parallel16 as runner


def test_below_user_floor_defers_without_starting_native(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=19 * 1024**3))
    monkeypatch.setattr(runner, "evaluate", lambda *args: (_ for _ in ()).throw(AssertionError("unexpected native launch")))
    row = runner.evaluate_with_disk_floor({"id": "case"}, tmp_path)
    assert row["status"] == "deferred_disk_floor"
    assert (tmp_path / "case/receipt.json").exists()


def test_above_user_floor_passes_original_case_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=21 * 1024**3))
    expected = {"id": "case", "environment": {}}
    monkeypatch.setattr(runner, "evaluate", lambda case, output: case)
    assert runner.evaluate_with_disk_floor(expected, tmp_path) is expected
