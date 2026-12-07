"""Transport supervision should bound an unmoving hold."""
import numpy as np
import pytest

from controllers.two5_source1.geometry.d_supervisor import DSupervisor


class BaseTransport:
    def reset(self, context):
        self.stage = "TRANSPORT"
        self.batch_index = 0
        self.total_steps = self.phase_steps = 0
        self._target_clear_pose = None

    def act(self, observation, scene):
        self.total_steps += 1
        self.phase_steps += 1
        return "transport"

    def _snapshot_pose(self, observation):
        return observation["position"], observation["rotation"]

    def _hold(self):
        return "hold"

    def _finish_unknown(self, reason):
        self.failure_reason = reason
        self.stage = "UNVERIFIED"


class Controller(DSupervisor, BaseTransport):
    _d_checker = object()

    def _d_pressure_alarm(self, observation):
        return False

    def _start_source_recovery(self, reason, carrying=False):
        assert carrying
        self.recovery_reason = reason
        if self.recovery_allowed:
            self.stage = "RECOVER_PATH"


@pytest.mark.parametrize("recovery_allowed", [True, False])
def test_stationary_transport_stops_repeating_the_same_attempt(recovery_allowed):
    control = Controller()
    control.reset()
    control.recovery_allowed = recovery_allowed
    scene = {"target_box": {"anchor_confirmed": False}}
    observation = {"position": np.zeros(3), "rotation": np.eye(3)}

    for _ in range(37):
        action = control.act(observation, scene)
        if control.stage != "TRANSPORT":
            break

    assert action == "hold"
    assert control.stage == ("RECOVER_PATH" if recovery_allowed else "UNVERIFIED")


def test_slow_transport_with_observable_progress_continues():
    control = Controller()
    control.reset()
    control.recovery_allowed = True
    scene = {"target_box": {"anchor_confirmed": False}}
    for index in range(70):
        observation = {
            "position": np.array([index * 0.00025, 0, 0]),
            "rotation": np.eye(3),
        }
        assert control.act(observation, scene) == "transport"
    assert control.stage == "TRANSPORT"
