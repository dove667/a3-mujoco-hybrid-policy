"""Bounded insertion correction from public wrist force and end-effector pose."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


class ContactInsertion:
    def __init__(self, force_relief=True, max_attempts=2):
        self.force_relief = force_relief
        self.max_attempts = max_attempts
        self.batch = None
        self.free_force = deque(maxlen=5)
        self.attempts = 0
        self.retract_target = None
        self.retract_steps = 0

    def apply(self, observation, control, action):
        action = np.asarray(action).copy()
        if control.stage != "PLACE" or control._placement_goal is None:
            return action, None
        if self.batch != control.batch_index:
            self.__init__(force_relief=self.force_relief, max_attempts=self.max_attempts)
            self.batch = control.batch_index
        pose = np.asarray(observation["observation.eef_pose"], float)[:7]
        force = np.asarray(observation["observation.force"], float)[:3]
        goal, rotation = control._placement_goal
        height = float(pose[2] - goal[2])
        # Both wrist sensor and EEF sites share the flange orientation.
        tool_rotation = Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()
        event = None
        if self.retract_target is None:
            if height > .025:
                self.free_force.append(force.copy())
            elif (self.force_relief and len(self.free_force) == 5
                  and height > .008 and self.attempts < self.max_attempts):
                residual = force - np.median(self.free_force, axis=0)
                relief = -tool_rotation @ residual
                lateral = float(np.linalg.norm(relief[:2]))
                if np.linalg.norm(residual) >= .65 and lateral >= .35:
                    shift = .002 * relief[:2] / lateral
                    corrected = np.asarray(goal).copy()
                    corrected[:2] += shift
                    control._placement_goal = (corrected, rotation)
                    self.retract_target = pose[:3].copy()
                    self.retract_target[:2] += shift
                    self.retract_target[2] += .003
                    self.retract_steps = 0
                    self.attempts += 1
                    event = {"event": "public_contact_insertion", "batch": self.batch,
                        "attempt": self.attempts, "height_remaining_m": height,
                        "force_residual_n": residual.tolist(), "shift_xy_m": shift.tolist()}
        if self.retract_target is not None:
            self.retract_steps += 1
            delta = self.retract_target - pose[:3]
            distance = float(np.linalg.norm(delta))
            if distance < .0008 or self.retract_steps > 12:
                self.retract_target = None
            else:
                action[:3] = delta * min(.35, .0012 / distance) / control.translation_scale
                return action, event
        # Slow final insertion so contact feedback arrives before large tilt.
        displacement = action[:3] * control.translation_scale
        length = float(np.linalg.norm(displacement))
        if length > .0012:
            action[:3] *= .0012 / length
        return action, event
