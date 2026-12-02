"""Keep an already requested release gap while the wrist disengages."""

import numpy as np


class ReleaseOpeningGuard:
    EXIT_STAGES = {'OPEN', 'RELEASE_LIFT', 'RETRACT', 'TARGET_RETREAT',
                   'TARGET_OBSERVE', 'VERIFY'}

    def __init__(self, emit):
        self.emit = emit
        self.batch = None
        self.goal = None
        self.logged = set()

    def apply(self, control, previous_stage, action):
        if control.batch_index != self.batch:
            self.batch = control.batch_index
            self.goal = None
        if (previous_stage == 'OPEN' and not control._repairing
                and np.isfinite(control._release_goal)):
            self.goal = float(np.clip(control._release_goal, 0., 1.))
        if (self.goal is None or control._repairing or control.stage == 'OPEN'
                or control.stage not in self.EXIT_STAGES
                or previous_stage not in self.EXIT_STAGES):
            return action
        revised = np.asarray(action).copy()
        command = 2 * self.goal - 1
        if revised[6] < command - 1e-8:
            revised[6] = command
            key = self.batch, control.stage
            if key not in self.logged:
                self.emit({'event': 'maintain_release_opening', 'batch': self.batch,
                           'stage': control.stage, 'previous_stage': previous_stage,
                           'previous_gripper_command': float(action[6]),
                           'release_gap_opening_command': self.goal})
                self.logged.add(key)
        control.opening = max(control.opening, self.goal)
        return revised
