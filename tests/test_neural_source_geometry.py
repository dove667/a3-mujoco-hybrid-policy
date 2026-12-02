"""Model pose proposals retain measured grasp checks and bounded source motion."""

from types import SimpleNamespace

import numpy as np
import pytest
from neural_source_geometry import NeuralSourceGeometry
from v10_leaves_17e0363838a9.two10_inner.rule_controller import (
    RuleController,
    gap_from_opening,
)


def setup():
    c = SimpleNamespace(
        stage="LOCAL_ALIGN",
        count=5,
        batch_index=1,
        total_steps=100,
        remaining_steps=12000,
        source_column=3,
        _alignment_attempt_views=2,
        current_report={"alignment_verified": None},
        batch_reports=[],
        completed_indices=[23, 24, 25, 26, 27],
        _carrying_recovery=False,
        ledger={
            "planned_indices": list(range(44, 49)),
            "held_indices": [],
            "taken_indices": [],
            "extracted_candidate_indices": [],
        },
        geometry=SimpleNamespace(
            cookie_model_z_m=0.7685, source_bin_wall_height_m=0.026
        ),
        half_size=np.array([0.025, 0.004166666666666667, 0.0125]),
        _selected_center=np.array([0.19, 0.28, 0.7685]),
    )
    c.sentinel = np.zeros(14)
    c.servo_action = np.ones(14)
    c._hold = lambda: c.sentinel
    c._local_align = lambda obs, scene: c.sentinel

    def act(obs, scene):
        c.total_steps += 1
        return c._local_align(obs, scene)

    c.act = act
    c._apply_group_geometry = lambda group: RuleController._apply_group_geometry(
        c, group
    )
    c._snapshot_pose = lambda obs: (
        np.asarray(obs["observation.eef_pose"])[:3],
        np.eye(3),
    )
    c.targets = []
    c._servo = lambda obs, target, rotation, *args: (
        c.targets.append((np.array(target), np.array(rotation))) or c.servo_action,
        True,
    )
    c._advance = lambda stage: setattr(c, "stage", stage)
    c.failures = []

    def recover(reason, carrying=False):
        c.failures.append(reason)
        c.stage = "RECOVER_PATH"

    c._start_source_recovery = recover
    p = np.ones(80)
    upright = np.ones(80)
    events = []
    helper = NeuralSourceGeometry(
        c, np.array([0.074, 0.25, 0.237, 0.25]), p, upright, events.append
    )
    obs = {
        "observation.force": np.zeros(18),
        "observation.eef_pose": np.r_[0.19, 0.28, 0.85, 1, 0, 0, 0],
    }
    scene = {"group": {"confidence": 0}, "local_align": {"valid": False}}
    return c, helper, obs, scene, events, p, upright


@pytest.mark.parametrize(
    "gate",
    [
        "views",
        "presence",
        "upright",
        "budget",
        "held",
        "verified",
        "legacy_group",
        "legacy_valid",
        "column",
    ],
)
def test_ineligible_proposal_preserves_original_action(gate):
    c, helper, obs, scene, events, _, _ = setup()
    if gate == "views":
        c._alignment_attempt_views = 1
    elif gate == "presence":
        helper.presence[44] = 0.94
    elif gate == "upright":
        helper.upright[44] = 0.97
    elif gate == "budget":
        c.remaining_steps = 299
    elif gate == "held":
        c.ledger["held_indices"] = [44]
    elif gate == "verified":
        c.batch_reports = [{"batch_index": 1, "grasp_verified": True}]
    elif gate == "legacy_group":
        scene["group"]["confidence"] = 0.45
    elif gate == "legacy_valid":
        scene["local_align"] = {"valid": True, "confidence": 0.8}
    else:
        helper.blocked_columns.add(3)
    assert c.act(obs, scene) is c.sentinel
    assert not events


def test_three_clearance_phases_handoff_without_faking_alignment():
    c, helper, obs, scene, events, _, _ = setup()
    for _ in range(3):
        assert c.act(obs, scene) is c.servo_action
    assert c.stage == "DESCEND"
    assert c.current_report["alignment_verified"] is False
    assert "grasp_verified" not in c.current_report
    assert [e["event"] for e in events] == [
        "begin_public_neural_source_geometry",
        "handoff_neural_source_geometry_to_native_descend",
    ]
    assert len(c.targets) == 3
    assert c.targets[0][0][0] == obs["observation.eef_pose"][0]
    assert c.targets[0][0][1] == obs["observation.eef_pose"][1]
    assert c.targets[1][0][2] >= c.targets[2][0][2] + 0.015
    expected_span = 4 * 0.0088333333333333 + 2 * c.half_size[1]
    assert np.isclose(gap_from_opening(c.opening), expected_span + 0.0015)


def test_contact_aborts_before_another_neural_motion():
    c, helper, obs, scene, events, _, _ = setup()
    c.act(obs, scene)
    obs["observation.force"][12] = 0.13
    assert c.act(obs, scene) is c.sentinel
    assert c.stage == "RECOVER_PATH"
    assert len(c.failures) == 1
    assert events[-1]["event"] == "abort_public_neural_source_geometry"


def test_timeout_is_bounded_and_restoration_preserves_parent():
    c, helper, obs, scene, events, _, _ = setup()
    original_act, original_local = helper.original_act, helper.original_local
    c.act(obs, scene)
    c.total_steps += 81
    c.act(obs, scene)
    assert c.stage == "RECOVER_PATH"
    assert "budget" in c.failures[-1]
    helper.restore()
    assert c.act is original_act and c._local_align is original_local


def test_source_contact_blocks_the_column_even_for_a_new_window():
    c, helper, obs, scene, events, _, _ = setup()
    c.stage = "DESCEND"
    obs["observation.force"][12] = 0.5
    c.act(obs, scene)
    c.stage = "LOCAL_ALIGN"
    obs["observation.force"][12] = 0
    c.ledger["planned_indices"] = list(range(45, 50))
    assert c.act(obs, scene) is c.sentinel
    assert 3 in helper.blocked_columns and not events
