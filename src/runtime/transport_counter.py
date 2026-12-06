"""Count target-side release attempts preceded by a confirmed loaded crossing."""

from collections import deque

LOAD_CONTACT_N = 0.5
MAX_CLOSED_GRIP = 0.35
CORRIDOR_Y = (0.17, 0.22)
MIN_CARRY_Z = 0.805
MAX_TARGET_Y = 0.17
MIN_ADVANCE_M = 0.0003
NEW_TRIP_Y = 0.24


class TransportCounter:
    def __init__(self):
        self.stage = 0
        self.loaded = False
        self.previous_y = None
        self.contact_steps = deque(maxlen=9)

    def observe(self, observation, step):
        _, y, z = observation["observation.eef_pose"][:3]
        grip = observation["observation.state"][7]
        pads = observation["observation.force"][12:14]
        advancing = self.previous_y is not None and self.previous_y - y >= MIN_ADVANCE_M
        self.previous_y = y
        if y >= NEW_TRIP_Y:
            self.loaded = False
            self.contact_steps.clear()
        if CORRIDOR_Y[0] <= y <= CORRIDOR_Y[1] and advancing and z >= MIN_CARRY_Z:
            if grip <= MAX_CLOSED_GRIP and min(pads) >= LOAD_CONTACT_N:
                self.contact_steps.append(step)
                if len(self.contact_steps) >= 4 and step - self.contact_steps[-4] <= 8:
                    self.loaded = True
        if self.loaded and y <= MAX_TARGET_Y and grip > MAX_CLOSED_GRIP:
            self.loaded = False
            self.contact_steps.clear()
            self.stage = min(self.stage + 1, 3)
            return True
        return False
