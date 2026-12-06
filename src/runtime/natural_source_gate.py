"""Detect source re-entry using only proprioception and tactile observations."""

from transport_counter import TransportCounter

MIN_SOURCE_Y_M = 0.235
MAX_SOURCE_Y_M = 0.267
MIN_WRIST_X_M = 0.095
MAX_WRIST_X_M = 0.132
MIN_WRIST_Z_M = 0.827
MAX_WRIST_Z_M = 0.868
MIN_OPENING = 0.85
MAX_FREE_PAD_FORCE_N = 0.30


class NaturalSourceGate:
    def __init__(self):
        self.transport = TransportCounter()
        self.release_step = None

    def observe(self, observation, step):
        self.transport.observe(observation, step)
        if self.transport.stage > 0 and self.release_step is None:
            self.release_step = step
        if self.release_step is None or self.transport.stage != 1:
            return False
        x, y, z = observation["observation.eef_pose"][:3]
        grip = observation["observation.state"][7]
        pads = observation["observation.force"][12:14]
        return (MIN_WRIST_X_M <= x <= MAX_WRIST_X_M and MIN_SOURCE_Y_M <= y <= MAX_SOURCE_Y_M
                and MIN_WRIST_Z_M <= z <= MAX_WRIST_Z_M and grip >= MIN_OPENING
                and max(pads) < MAX_FREE_PAD_FORCE_N)
