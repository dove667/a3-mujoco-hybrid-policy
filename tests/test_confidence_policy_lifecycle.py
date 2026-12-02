"""Exercise the real adapter when the parent reset closes the previous episode."""

import importlib
import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


def test_selector_is_reinstalled_after_parent_reset(monkeypatch):
    planning = ModuleType("occupancy_planning_policy")
    original = lambda *args: []
    planning.select_disjoint_windows = original

    class Parent:
        def __init__(self):
            self.events = []
            self.executed_actions = []

        def reset(self):
            self.close()

        def start(self, observation):
            self.groups = planning.select_disjoint_windows(observation, 4, 0.95)

        def close(self):
            pass

    modules = {
        "occupancy_planning_policy": planning,
        "public_dual_geometry_policy": SimpleNamespace(
            EnabledNominalDualDiagnostic=Parent
        ),
        "dual_target_continuation": SimpleNamespace(
            install_base_geometry_hook=lambda: None
        ),
        "multitarget_policy": SimpleNamespace(configured=lambda kind: kind()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = os.environ.get(
        "A3_CONFIDENCE_POLICY_TEST_MODULE", "confidence_source_policy_r2"
    )
    monkeypatch.delitem(sys.modules, name, raising=False)
    adapter = importlib.import_module(name)
    policy = adapter.make_candidate()
    policy.reset()
    policy.start(np.ones(80))
    assert len(policy.groups) == 4
    assert policy.events[0]["event"] == "initial_rgb_confidence_source_plan"
    policy.close()
    assert planning.select_disjoint_windows is original
    assert adapter.ACTIVE is None
    monkeypatch.delitem(sys.modules, name)
