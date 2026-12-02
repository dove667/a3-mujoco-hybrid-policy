"""Retreat vertically on early unilateral force during the first source descent."""

import math

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from stable90_policy import Stable90Diagnostic, make_candidate as make_control


RETREAT_M = .025


def unilateral_contact(pads):
    """Select an early load on one pad while the opposite pad is nearly clear."""
    return (len(pads) == 2 and all(math.isfinite(force) for force in pads)
            and 4. <= max(pads) < 20. and min(pads) <= 1.)


class FirstSourceRetreat:
    def __init__(self, controller, emit):
        self.controller = controller
        self.emit = emit
        self.original = controller.act
        self.triggered = False
        controller.act = self.act

    def act(self, observation, scene):
        control = self.controller
        if (not self.triggered and control.stage == "DESCEND" and control.batch_index == 0
                and not control._repairing and control._source_path
                and control.remaining_steps >= 300):
            pads = control._touch(observation)
            if unilateral_contact(pads):
                self.start_retreat(observation, pads)
        return self.original(observation, scene)

    def start_retreat(self, observation, pads):
        control = self.controller
        position, rotation = control._snapshot_pose(observation)
        control._obs = observation
        control.actual_opening = float(observation["observation.state"][7])
        control._start_source_recovery("early unilateral force during first empty source descent")
        control._recovery_waypoints = [(position + np.array([0., 0., RETREAT_M]), rotation)]
        self.triggered = True
        self.emit({
            "event": "start_early_first_source_retreat",
            "controller_step": control.total_steps,
            "source_batch": control.batch_index,
            "pad_forces_n": [float(value) for value in pads],
            "goal_xyz_m": control._recovery_waypoints[0][0].tolist(),
        })

    def restore(self):
        self.controller.act = self.original


class FirstSourceRetreatDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        super().start(observation)
        control = self.inner.controller if self.variable_branch else policy_controller(self)
        self.first_source_retreat = FirstSourceRetreat(control, self.emit_neural) if control else None

    def reset(self, context):
        self.restore_first_source_retreat()
        super().reset(context)

    def close(self):
        self.restore_first_source_retreat()
        super().close()

    def restore_first_source_retreat(self):
        helper = getattr(self, "first_source_retreat", None)
        if helper is not None:
            helper.restore()
            self.first_source_retreat = None


def make_candidate():
    install_base_geometry_hook()
    return configured(FirstSourceRetreatDiagnostic)
