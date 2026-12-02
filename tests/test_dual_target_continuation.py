"""Exercise four transfers using public source occupancy and per-target progress."""

import importlib

import numpy as np
import pytest
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.contracts import EpisodeContext
from a3_dual_arm_sim.paths import resource_root
from v10_leaves_17e0363838a9.two5_inner.rule_controller import RuleController


def module():
    return importlib.import_module("dual_target_continuation")


def controller():
    control = RuleController(load_config(resource_root() / "configs/cookie_batch.yaml"))
    control.reset(
        EpisodeContext(
            seed=0,
            task="Transfer 10 cookies from source column 2.",
            action_mode="cartesian_delta",
        )
    )
    return control


def groups():
    return [
        dict(column=2, start=0, indices=list(range(20, 25))),
        dict(column=2, start=5, indices=list(range(25, 30))),
    ]


def test_extra_windows_preserve_both_original_packets_and_exclude_their_indices():
    chosen = module().extend_source_groups(groups(), np.ones(80))
    assert chosen[:2] == groups() and len(chosen) == 4
    ids = [i for g in chosen for i in g["indices"]]
    assert len(ids) == len(set(ids)) == 20
    for g in chosen[2:]:
        assert len(g["indices"]) == 5


def test_insufficient_public_source_evidence_abstains():
    p = np.zeros(80)
    p[20:30] = 1
    assert module().extend_source_groups(groups(), p) is None


@pytest.mark.parametrize("change", ["clock", "stage", "large", "different_counts"])
def test_active_or_different_controllers_are_not_rewritten(change):
    c = controller()
    if change == "clock":
        c.total_steps = 1
    if change == "stage":
        c.stage = "APPROACH"
    if change == "large":
        c.is_2x10 = True
    if change == "different_counts":
        c.batch_sizes = [4, 6]
    original = list(c.batch_sizes)
    assert not module().install_continuation(
        c,
        groups()
        + [
            dict(column=2, start=10, indices=list(range(30, 35))),
            dict(column=2, start=15, indices=list(range(35, 40))),
        ],
    )
    assert c.batch_sizes == original


def installed():
    c = controller()
    full = module().extend_source_groups(groups(), np.ones(80))
    assert module().install_continuation(c, full)
    return c


@pytest.mark.parametrize(
    "batch,column,target,expected",
    [(0, 0, 0, 5), (1, 1, 1, 5), (2, 1, 0, 10), (3, 0, 1, 10)],
)
def test_per_target_requests_and_bounds_do_not_mix_boxes(
    batch, column, target, expected
):
    c = installed()
    c.batch_index = batch
    for entry in c.batch_ledger:
        entry["target_local_bounds"] = [[0, 1], [0, 1], [0, 1]]
    r = c.perception_request()
    assert r["target_column"] == column and r["expected_target_count"] == expected
    assert r["batch_index"] == batch and c.batch_index == batch
    assert all(e["batch_index"] % 2 == target for e in r["placed_bounds_by_batch"])


@pytest.mark.parametrize("batch,column", [(0, 0), (1, 1), (2, 1), (3, 0)])
def test_base_geometry_selects_local_column_without_changing_actual_ledger(
    batch, column
):
    c = installed()
    c.batch_index = batch
    c._held_cookie_local = np.eye(3)
    c._held_center_local = np.zeros(3)
    c._target_box_reference = None
    c._place_box_frozen = False
    scene = {"target_box": {"center": np.zeros(3), "yaw": 0.0, "confidence": 1.0}}
    point, _ = module().local_column_place(c, scene)
    assert point[0] == pytest.approx(np.unique(c.slots[:, 0])[column])
    assert c.batch_index == batch and c.ledger["batch_index"] == batch


def test_placement_count_is_local_to_each_target():
    c = installed()
    c.batch_index = 2
    p = {
        "state": "valid",
        "confidence": 1.0,
        "count": 10,
        "count_confidence": 1.0,
        "count_scope": "target",
    }
    assert c._placement_state({"placement": p})[0] == "valid"
    assert c._placement_state({"placement": {**p, "count": 15}})[0] == "invalid"
    assert (
        c._placement_state({"placement": {**p, "count": 5, "count_scope": "batch"}})[0]
        == "valid"
    )
