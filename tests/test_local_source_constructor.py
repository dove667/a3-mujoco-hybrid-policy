"""Exercise the actual inherited actor constructor before its first reset."""

import importlib
import json
import os
from dataclasses import make_dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from slot_presence_reader import SlotPresenceReader

ROOT = Path(__file__).resolve().parents[1]


def test_actor_constructed_presence_reader_uses_selected_local_model(
    monkeypatch, tmp_path
):
    module = importlib.import_module(
        os.environ.get("A3_LOCAL_CONSTRUCTOR_TEST_MODULE", "local_source_policy_r2")
    )
    monkeypatch.setenv("A3_PUBLIC_FRAME_DIR", str(tmp_path / "frames"))
    torch.set_num_threads(4)
    folder = (
        ROOT
        / "experiments/2026-11-28-local-source-factorial16-r1/2x10-cross-column-basic-1780891647-local_fast"
    )
    observation = {
        f"observation.images.{camera}": cv2.cvtColor(
            cv2.imread(str(folder / "frames" / f"initial-public-{camera}.png")),
            cv2.COLOR_BGR2RGB,
        )
        for camera in ("front", "left_wrist")
    }
    policy = module.LocalFast(os.environ["A3_CAPACITY_WEIGHTS"], "cpu")
    expected = SlotPresenceReader(
        os.environ["A3_SOURCE_SLOT_WEIGHTS"], os.environ["A3_SOURCE_GRID_WEIGHTS"]
    ).read(observation)
    actual = policy.occupancy_reader.read(observation)
    np.testing.assert_array_equal(actual, expected)
    assert policy.occupancy_reader.read_calls == 1
    saved = json.loads((folder / "policy-trace.json").read_text())
    old = next(
        e["probability"]
        for e in saved
        if e.get("event") == "initial_rgb_source_occupancy"
    )
    assert np.max(np.abs(actual - old)) > 0.9

    context_type = make_dataclass("Context", [("task", str), ("seed", int)])
    policy.reset(context_type("Fill in the box", 999))
    assert policy.occupancy_reader.read_calls == 0
    np.testing.assert_array_equal(policy.occupancy_reader.read(observation), expected)
    from occupancy_runtime import SourceOccupancyReader

    later = SourceOccupancyReader(os.environ["A3_SOURCE_OCCUPANCY_WEIGHTS"])
    np.testing.assert_array_equal(later.read(observation), expected)
    assert policy.source_reader_scope.reads == 1
    policy.close()
