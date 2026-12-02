"""Check the inherited inset is suppressed only in the public four-packet plan."""

from types import SimpleNamespace

import numpy as np
import pytest

from evaluate_planned_source_inset import FirstPlacementInset


def active(batch=0, stage="PLACE", four=True, yaw=0.0):
    control = SimpleNamespace(
        stage=stage,
        batch_index=batch,
        _placement_goal=(np.array([0.1, 0.2, 0.8]), np.eye(3)),
        _target_box_reference={"yaw": yaw},
        total_steps=100,
        source_column=1,
        batch_sizes=[5] * 4 if four else [5, 5],
        public_target_columns=(0, 1, 1, 0),
    )
    obj = object.__new__(FirstPlacementInset)
    obj.previous_goal = None
    obj.plan = [{"column": 1, "start": 0}] * 4
    obj.trace = []
    obj.transfer = SimpleNamespace(
        controller=control,
        act=lambda observation, task: np.zeros(14),
        finished=False,
        phase_name=stage,
    )
    return obj


def install(obj, events):
    from column_clearance import preserve_first_column_goal

    return preserve_first_column_goal(obj, events.append)


def test_legacy_first_inset_really_consumes_four_mm_of_column_gap():
    obj = active()
    before = obj.transfer.controller._placement_goal[0].copy()
    obj.transfer_step({}, "")
    np.testing.assert_allclose(
        obj.transfer.controller._placement_goal[0] - before, [0.004, 0, 0]
    )


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_public_four_packet_plan_preserves_first_goal_and_identity(yaw):
    obj = active(yaw=yaw)
    events = []
    goal = obj.transfer.controller._placement_goal
    assert install(obj, events)
    obj.transfer_step({}, "")
    obj.transfer_step({}, "")
    assert obj.transfer.controller._placement_goal is goal
    assert len(events) == 1
    np.testing.assert_array_equal(goal[0], [0.1, 0.2, 0.8])


def test_two_packet_plan_keeps_original_first_inset():
    obj = active(four=False)
    events = []
    assert not install(obj, events)
    obj.transfer_step({}, "")
    np.testing.assert_allclose(
        obj.transfer.controller._placement_goal[0], [0.104, 0.2, 0.8]
    )
    assert events == []


def test_later_packet_and_transport_are_unchanged():
    for batch, stage in [(1, "PLACE"), (0, "TRANSPORT")]:
        obj = active(batch=batch, stage=stage)
        events = []
        goal = obj.transfer.controller._placement_goal
        assert install(obj, events)
        obj.transfer_step({}, "")
        assert obj.transfer.controller._placement_goal is goal
        assert events == []
