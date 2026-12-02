"""Check real checkpoint scoping and the actual policy reset lifecycle."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_real_presence_override_keeps_upright_outputs_and_rng():
    from occupancy_runtime import SourceOccupancyReader
    from slot_presence_reader import SlotPresenceReader
    from source_reader_override import SourceReaderOverride
    from upright_grid_runtime import UprightGridReader

    torch.set_num_threads(4)
    data = ROOT / "experiments/2026-11-25-source-origin-data-r2"
    row = next(
        json.loads(line)
        for line in (data / "episodes.jsonl").read_text().splitlines()
        if json.loads(line)["split"] == "validation"
    )
    observation = {
        f"observation.images.{camera}": cv2.cvtColor(
            cv2.imread(str(data / row["images"][camera]["path"])), cv2.COLOR_BGR2RGB
        )
        for camera in ("front", "left_wrist")
    }
    source = (
        ROOT / "experiments/2026-11-26-source-occupancy-training-r4/model/selected.pt"
    )
    upright = ROOT / "experiments/2026-11-26-upright-grid-training-r1/model/selected.pt"
    local = ROOT / "experiments/2026-11-28-source-slot-classifier-r2/model/selected.pt"
    grid = ROOT / "experiments/2026-11-25-source-grid-training-r1/model/selected.pt"
    before = UprightGridReader(upright).read(observation)
    expected = SlotPresenceReader(local, grid).read(observation)
    original = SourceOccupancyReader.__init__
    scope = SourceReaderOverride(
        SourceOccupancyReader, source, lambda: SlotPresenceReader(local, grid)
    )
    random_state = torch.random.get_rng_state().clone()
    scope.install()
    try:
        actual = SourceOccupancyReader(source).read(observation)
        retained = UprightGridReader(upright).read(observation)
        assert np.array_equal(actual, expected)
        assert np.array_equal(before, retained)
        assert scope.instances == scope.reads == 1
        assert torch.equal(random_state, torch.random.get_rng_state())
    finally:
        scope.restore()
    assert SourceOccupancyReader.__init__ is original


def test_actual_policy_reset_survives_parent_close(monkeypatch, tmp_path):
    import local_source_policy as policy_module
    from transport_step_cap_policy_r2 import TransportStepDiagnostic

    class Reader:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def read(self, observation):
            return "old"

    class Local:
        def __init__(self, *args):
            pass

        def read(self, observation):
            return "local"

    def parent_reset(self, context):
        self.close()
        self.reader = Reader(tmp_path / "presence.pt")
        self.started = False

    monkeypatch.setenv("A3_SOURCE_OCCUPANCY_WEIGHTS", str(tmp_path / "presence.pt"))
    monkeypatch.setenv("A3_SOURCE_SLOT_WEIGHTS", str(tmp_path / "slot.pt"))
    monkeypatch.setenv("A3_SOURCE_GRID_WEIGHTS", str(tmp_path / "grid.pt"))
    monkeypatch.setattr(policy_module, "SourceOccupancyReader", Reader)
    monkeypatch.setattr(policy_module, "SlotPresenceReader", Local)
    monkeypatch.setattr(TransportStepDiagnostic, "reset", parent_reset)
    monkeypatch.setattr(TransportStepDiagnostic, "close", lambda self: None)
    original = Reader.__init__
    policy = object.__new__(policy_module.LocalFast)
    policy.emit_neural = lambda event: None
    try:
        policy.reset(None)
        assert policy.reader.read({}) == "local"
        policy.reset(None)
        assert policy.reader.read({}) == "local"
    finally:
        policy.close()
    assert Reader.__init__ is original
