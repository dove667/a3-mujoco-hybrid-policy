"""Keep the transition action unchanged and refine only the following placement."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from target_refinement_scope import TargetRefinementScope


class Control:
    def __init__(self, observed=True):
        self.total_steps = 10
        self.batch_index = 0
        self.stage = "TRANSPORT"
        self._v9_preplace_observed = {0} if observed else set()
        self.current_report = {}
        self._placement_goal = None
        self._target_box_reference = None
        self.original_action = np.arange(14, dtype=float)

    def act(self, observation, scene):
        self.total_steps += 1
        if observation.get("freeze"):
            self._target_box_reference = copy.deepcopy(scene["target_box"])
            self._placement_goal = (np.array([0.2, 0.3, 0.4]), np.eye(3))
            self.stage = "PLACE"
        return self.original_action.copy()


def scene(x=0.096):
    return {
        "target_box": {
            "center": [0.1, 0.1, 0.75],
            "yaw": 0.02,
            "confidence": 0.7,
            "anchor_confirmed": False,
            "geometry_version": "target0",
            "update_rejected": {
                "candidate_center": [x, 0.1, 0.75],
                "candidate_yaw": 0.02,
            },
        }
    }


def confirm_and_freeze(control):
    control.act({}, scene())
    control.total_steps = 14
    current = scene(0.0961)
    original = copy.deepcopy(current)
    action = control.act({"freeze": True}, current)
    assert current == original
    np.testing.assert_array_equal(action, control.original_action)
    return action


def test_goal_changes_after_transition_action_and_report_matches():
    control = Control()
    events = []
    scope = TargetRefinementScope(control, events.append)
    confirm_and_freeze(control)
    np.testing.assert_allclose(control._placement_goal[0], [0.198025, 0.3, 0.4])
    assert events[0]["first_effective_motor"] == 15
    assert events[0]["measurement_motors"] == [10, 14]
    np.testing.assert_array_equal(
        control.current_report["placement_goal_position"], control._placement_goal[0]
    )
    scope.restore()


def test_without_completed_observation_does_not_change_goal():
    control = Control(observed=False)
    scope = TargetRefinementScope(control, lambda event: None)
    confirm_and_freeze(control)
    np.testing.assert_array_equal(control._placement_goal[0], [0.2, 0.3, 0.4])
    scope.restore()


def test_batch_change_cannot_reuse_previous_measurements():
    control = Control()
    scope = TargetRefinementScope(control, lambda event: None)
    control.act({}, scene())
    control.batch_index = 1
    control._v9_preplace_observed.add(1)
    control.total_steps = 20
    control.act({"freeze": True}, scene(0.0961))
    np.testing.assert_array_equal(control._placement_goal[0], [0.2, 0.3, 0.4])
    scope.restore()


def test_restore_preserves_original_callable_and_detects_other_owner():
    control = Control()
    original = control.act
    scope = TargetRefinementScope(control, lambda event: None)
    scope.restore()
    assert control.act == original
    scope.restore()
    other = TargetRefinementScope(control, lambda event: None)
    control.act = SimpleNamespace()
    with pytest.raises(ValueError):
        other.restore()
