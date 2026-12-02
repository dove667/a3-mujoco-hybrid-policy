"""Align above the source without altering descent, width or force verification."""


import numpy as np
import pytest
from high_preinsert_scope import HighPreinsertScope


class Control:
    def __init__(self):
        self.stage = "ALIGN_APPROACH"
        self.batch_index = 0
        self.total_steps = 10
        self._preinsert = np.array([0.18, 0.35, 0.79])
        self.received = None

    def _servo(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        self.received = np.asarray(target).copy(), rotation, speed, tolerance
        return np.r_[target, np.zeros(11)], False


@pytest.mark.parametrize("stage", ["ALIGN_APPROACH", "LOCAL_ALIGN", "ALIGN_RETURN"])
def test_only_preinsert_target_is_raised_without_mutating_controller(stage):
    control = Control()
    control.stage = stage
    events = []
    scope = HighPreinsertScope(control, events.append, clearance=0.01)
    original = control._preinsert.copy()
    control._servo({}, control._preinsert.copy(), np.eye(3), 0.0015, 0.0007)
    np.testing.assert_array_equal(control._preinsert, original)
    np.testing.assert_allclose(control.received[0], original + [0, 0, 0.01])
    assert control.received[2:] == (0.0015, 0.0007)
    assert events[-1]["event"] == "raise_public_preinsert_observation"
    scope.restore()


@pytest.mark.parametrize("stage", ["APPROACH", "DESCEND", "CLOSE", "TRIAL_LIFT", "TRANSPORT", "PLACE", "RECOVER_PATH"])
def test_other_stages_keep_exact_target(stage):
    control = Control()
    control.stage = stage
    scope = HighPreinsertScope(control, lambda event: None, clearance=0.01)
    control._servo({}, control._preinsert, np.eye(3))
    np.testing.assert_array_equal(control.received[0], control._preinsert)
    scope.restore()


def test_distinct_observation_or_xy_coarse_target_is_not_raised():
    control = Control()
    scope = HighPreinsertScope(control, lambda event: None, clearance=0.01)
    target = control._preinsert + [0, 0, 0.006]
    control._servo({}, target, np.eye(3))
    np.testing.assert_array_equal(control.received[0], target)
    scope.restore()


def test_zero_clearance_is_exact_and_restore_checks_ownership():
    control = Control()
    original = control._servo
    scope = HighPreinsertScope(control, lambda event: None, clearance=0)
    control._servo({}, control._preinsert, np.eye(3))
    np.testing.assert_array_equal(control.received[0], control._preinsert)
    scope.restore()
    assert control._servo == original
    scope.restore()


@pytest.mark.parametrize("clearance", [-0.001, 0.03, float("nan")])
def test_invalid_clearance_fails_before_install(clearance):
    control = Control()
    original = control._servo
    with pytest.raises(ValueError):
        HighPreinsertScope(control, lambda event: None, clearance=clearance)
    assert control._servo == original


def test_real_controller_observes_raise_with_descend_target_unchanged():
    from test_large_source_view_bridge import setup

    control, scene, observation = setup()
    scene["group"].update(confidence=0.7, rotation=np.eye(3).tolist(), width_m=0.0416667)
    assert control._select(scene)
    control.stage = "ALIGN_APPROACH"
    original = control._preinsert.copy()
    observation["observation.eef_pose"][:3] = original
    observation["observation.eef_pose"][3:7] = [1, 0, 0, 0]
    pick = control._pick.copy()
    scope = HighPreinsertScope(control, lambda event: None, clearance=0.01)
    action, reached = control._servo(observation, control._preinsert, np.eye(3), 0.0025)
    assert not reached and action[2] > 0
    np.testing.assert_array_equal(control._preinsert, original)
    np.testing.assert_array_equal(control._pick, pick)
    scope.restore()
