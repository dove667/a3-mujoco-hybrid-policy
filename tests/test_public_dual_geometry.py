"""Check scoped constructor selection and restoration of the original source class."""

from types import SimpleNamespace

import pytest

from evaluate_two5_adjacent_window_lane_clearance import AdjacentWindowLaneClearance
from evaluate_two5_first_window_target_anchor import FirstWindowTargetAnchor


def owner(monkeypatch, *, fail=False):
    seen = []

    def legacy(self):
        seen.append("legacy")

    def nominal(self):
        seen.append("nominal")

    monkeypatch.setattr(AdjacentWindowLaneClearance, "start_transfer", legacy)
    monkeypatch.setattr(FirstWindowTargetAnchor, "start_transfer", nominal)
    obj = object.__new__(AdjacentWindowLaneClearance)
    obj.transfer = None

    def start():
        AdjacentWindowLaneClearance.start_transfer(obj)
        if fail:
            raise RuntimeError("constructor failure")
        obj.transfer = SimpleNamespace(controller=SimpleNamespace(total_steps=0))

    obj.start_transfer = start
    return obj, seen, legacy


def install(obj, eligible, events):
    from public_dual_geometry import scope_nominal_dual_start

    return scope_nominal_dual_start(obj, eligible, events.append)


def test_eligible_constructor_omits_legacy_lane_and_restores_class(monkeypatch):
    obj, seen, legacy = owner(monkeypatch)
    events = []
    assert install(obj, lambda: True, events)
    obj.start_transfer()
    assert seen == ["nominal"]
    assert AdjacentWindowLaneClearance.start_transfer is legacy
    assert events[0]["applied"]


def test_ineligible_source_keeps_legacy_constructor(monkeypatch):
    obj, seen, legacy = owner(monkeypatch)
    events = []
    assert install(obj, lambda: False, events)
    obj.start_transfer()
    assert seen == ["legacy"]
    assert AdjacentWindowLaneClearance.start_transfer is legacy
    assert not events[0]["applied"]


def test_constructor_exception_restores_class(monkeypatch):
    obj, seen, legacy = owner(monkeypatch, fail=True)
    assert install(obj, lambda: True, [])
    with pytest.raises(RuntimeError, match="constructor failure"):
        obj.start_transfer()
    assert seen == ["nominal"]
    assert AdjacentWindowLaneClearance.start_transfer is legacy
