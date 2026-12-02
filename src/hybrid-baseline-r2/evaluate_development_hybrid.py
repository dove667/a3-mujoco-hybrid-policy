"""Compose the current standard-task branches for the wider development screen."""

import json
from pathlib import Path

import numpy as np

import eval_fast_two_view_deposit_2x5 as placement
from evaluate_cross_column import CrossColumnVisual
from evaluate_fourth_deposit_clearance import FourthDepositClearance
from evaluate_inner_transport_clearance import ElevatedTransport
from evaluate_integrated import IntegratedPolicy
from evaluate_release import TeacherRelease
from evaluate_two5_descend_inset import DescendInsetPolicy
from instruction_policy import resolve_instruction


class FirstColumnTwo5(DescendInsetPolicy):
    def __init__(self, checkpoint, device):
        IntegratedPolicy.__init__(self, checkpoint, device)
        prior = Path(__file__).resolve().parents[1] / "2x5-placement-offset/prior.json"
        pose = np.asarray(json.loads(prior.read_text())["first_column_release_xyz_m"])
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError("Invalid first-column release prior")
        TeacherRelease.opening_pose_local = pose
        placement.FastFullColumnDeposit = TeacherRelease


class FirstColumnTwo10(FourthDepositClearance):
    def __init__(self, checkpoint, device):
        IntegratedPolicy.__init__(self, checkpoint, device)


class DevelopmentHybrid:
    action_mode = "joint_position"

    def __init__(self, checkpoint, device):
        self.checkpoint = checkpoint
        self.device = device
        self.controller = None

    def bind_env(self, env):
        self.env = env

    def reset(self, context):
        self.close()
        task, column, _ = resolve_instruction(context.task)
        if column == 1:
            branch = FirstColumnTwo5 if task == "2x5" else FirstColumnTwo10
            self.controller = branch(self.checkpoint, self.device)
            self.controller.bind_env(self.env)
            self.controller.reset(context)
            self.policy = self.controller.policy
        else:
            branch = ElevatedTransport if task == "2x5" and column in (2, 3) else CrossColumnVisual
            self.controller = branch(context)
            self.policy = self.controller

    @property
    def finished(self):
        return self.controller.finished

    def act(self, observation, task=""):
        return self.controller.act(observation, task)

    def close(self):
        if isinstance(self.controller, CrossColumnVisual):
            self.controller.policy.close()
        elif self.controller is not None:
            self.controller.close()
