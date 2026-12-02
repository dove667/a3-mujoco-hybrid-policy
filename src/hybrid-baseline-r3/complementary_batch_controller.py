"""Transfer the planned next five cookies using observed geometry and contact."""

import numpy as np

from complementary_deposit_2x10 import ComplementaryDepositServo
from geometry_grasp_policy import GeometryGraspPolicy

SOURCE_PITCH_M = 0.008827
SOURCE_LIFT_Z_M = 0.846


class HoldCommands:
    def __init__(self, env):
        self.env = env

    def act(self, _observation, _task=""):
        return self.env.last_applied_action.copy()


class ComplementaryBatchController:
    def __init__(self, env, first_goal, source_yaw, target_pose, start_step, variant="fast"):
        self.env = env
        self.target_pose = target_pose
        self.step = start_step
        shift = 5 * SOURCE_PITCH_M * np.array([-np.sin(source_yaw), np.cos(source_yaw), 0])
        self.second_goal = np.asarray(first_goal) + shift
        self.grasp = GeometryGraspPolicy(HoldCommands(env), variant)
        self.grasp.bind_env(env)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_goal(self.second_goal)
        self.second_deposit = None
        self.lift_goal = None
        self.carry_goal = None
        self.carry_steps = 0
        self.failure = None
        self.lift_steps = 0
        self.no_pad_steps = 0
        self.transitions = [{"step": start_step, "phase": "second_grasp"}]
        self.handoff = None

    @property
    def finished(self):
        return self.failure is not None or (self.second_deposit is not None and self.second_deposit.finished)

    def act(self, observation, task=""):
        self.step += 1
        if self.grasp.phase != "learned":
            return self.grasp.act(observation, task)
        if self.grasp.events[-1]["reason"] != "bilateral_contact_in_secure_jaw_range":
            self.failure = self.grasp.events[-1]["reason"]
            return self.env.last_applied_action.copy()
        if self.second_deposit is not None:
            return self.second_deposit.act(observation)
        if self.carry_goal is not None:
            return self.carry(observation)
        return self.lift(observation)

    def lift(self, observation):
        if self.lift_goal is None:
            self.lift_goal = np.array([*observation["observation.eef_pose"][:2], SOURCE_LIFT_Z_M])
            self.transitions.append({"step": self.step, "phase": "second_lift"})
        self.lift_steps += 1
        pads = observation["observation.force"][12:14]
        self.no_pad_steps = self.no_pad_steps + 1 if min(pads) < 0.20 else 0
        if self.no_pad_steps >= 4 or self.lift_steps >= 130:
            self.failure = "second lift contact or duration limit"
            return self.env.last_applied_action.copy()
        command, reached = self.grasp.cartesian_action(self.lift_goal, observation, 0.0012)
        if reached:
            self.handoff = {"step": self.step, "wrist": observation["observation.eef_pose"][:3].tolist(),
                            "pad_forces_n": pads.tolist(), "opening": float(observation["observation.state"][7])}
            self.carry_goal = np.array([self.target_pose[0] + 0.030, 0.170, SOURCE_LIFT_Z_M])
            self.transitions.append({"step": self.step, "phase": "second_loaded_transit"})
        return command

    def carry(self, observation):
        self.carry_steps += 1
        pads = observation["observation.force"][12:14]
        self.no_pad_steps = self.no_pad_steps + 1 if min(pads) < 0.20 else 0
        if self.no_pad_steps >= 4 or self.carry_steps >= 100:
            self.failure = "second loaded transit contact or duration limit"
            return self.env.last_applied_action.copy()
        command, reached = self.grasp.cartesian_action(self.carry_goal, observation, 0.0040)
        if reached:
            self.second_deposit = ComplementaryDepositServo(self.env, self.target_pose, observation)
            self.transitions.append({"step": self.step, "phase": "second_deposit"})
        return command
