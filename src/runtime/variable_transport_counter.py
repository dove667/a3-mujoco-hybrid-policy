"""Recognize loaded transfers over the 2×10 task's range of one to ten cookies."""

from collections import deque

from transport_counter import CORRIDOR_Y, MAX_TARGET_Y, MIN_ADVANCE_M, NEW_TRIP_Y

MIN_CARRY_Z_M = 0.795
MAX_LOADED_OPENING = 0.80
MIN_PAD_FORCE_N = 0.30
REQUIRED_CONTACT_SAMPLES = 3
CONTACT_WINDOW_STEPS = 9
MIN_RELEASE_OPENING_CHANGE = 0.035


class VariableTransportCounter:
    def __init__(self):
        self.stage = 0
        self.loaded = False
        self.previous_y = None
        self.contact_steps = deque(maxlen=REQUIRED_CONTACT_SAMPLES)
        self.loaded_opening = None

    def observe(self, observation, step):
        _, y, z = observation["observation.eef_pose"][:3]
        grip = observation["observation.state"][7]
        pads = observation["observation.force"][12:14]
        advancing = self.previous_y is not None and self.previous_y - y >= MIN_ADVANCE_M
        self.previous_y = y
        if y >= NEW_TRIP_Y:
            self.loaded = False
            self.contact_steps.clear()
            self.loaded_opening = None
        in_corridor = CORRIDOR_Y[0] <= y <= CORRIDOR_Y[1]
        if in_corridor and advancing and z >= MIN_CARRY_Z_M and grip <= MAX_LOADED_OPENING:
            if min(pads) >= MIN_PAD_FORCE_N:
                self.contact_steps.append(step)
                if (len(self.contact_steps) == REQUIRED_CONTACT_SAMPLES
                        and step - self.contact_steps[0] < CONTACT_WINDOW_STEPS):
                    self.loaded = True
                    if self.loaded_opening is None:
                        self.loaded_opening = grip
        if self.loaded and min(pads) >= MIN_PAD_FORCE_N:
            self.loaded_opening = min(self.loaded_opening, grip)
        released = (self.loaded and y <= MAX_TARGET_Y and min(pads) < MIN_PAD_FORCE_N
                    and grip - self.loaded_opening >= MIN_RELEASE_OPENING_CHANGE)
        if released:
            self.loaded = False
            self.contact_steps.clear()
            self.loaded_opening = None
            self.stage = min(self.stage + 1, 4)
            return True
        return False
