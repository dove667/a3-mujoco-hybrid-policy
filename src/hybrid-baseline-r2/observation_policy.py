"""Expose calibration and robot kinematics to the instruction-driven policy."""

import os

from instruction_policy import InstructionPolicy


class RobotCommands:
    """Allow only static robot configuration and command-side kinematics."""

    __slots__ = ("config", "_last_command", "_solve_ik")

    def __init__(self, env):
        self.config = env.config
        self._last_command = lambda: env.last_applied_action
        self._solve_ik = env.solve_ik

    @property
    def last_applied_action(self):
        return self._last_command()

    def solve_ik(self, position, quaternion, initial_q):
        return self._solve_ik(position, quaternion, initial_q=initial_q)


class ObservationPolicy(InstructionPolicy):
    def bind_env(self, env):
        super().bind_env(RobotCommands(env))


def make_policy():
    return ObservationPolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))
