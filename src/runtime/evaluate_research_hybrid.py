"""Route standard transfers and supported scene variations from public instructions."""

import os
from pathlib import Path

import cv2
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from evaluate_prefilled_column_transfer import PrefilledTransfer
from evaluate_snapshot_available_source import SnapshotAvailableSource
from evaluate_two10_short_batch_upright import ShortBatchUpright
from evaluate_two5_row_and_lift import RowAndLift
from instruction_policy import resolve_instruction


class StandardHybrid(RowAndLift):
    def reset(self, context):
        task, column, _ = resolve_instruction(context.task)
        if task == "2x10" and column in (2, 3):
            self.close()
            self.controller = ShortBatchUpright(context)
            self.policy = self.controller
        else:
            super().reset(context)


class StandardWithSourceSelection(SnapshotAvailableSource, StandardHybrid):
    pass


class PrefilledFallback(PrefilledTransfer):
    def occupied_column(self, observation):
        column = self.geometry_occupied_column(observation)
        selected_by = "geometry"
        if column is None:
            column = self.learned_occupied_column(observation)
            selected_by = "learned"
        self.selection["target_selected_by"] = selected_by if column is not None else "unresolved"
        cv2.setRNGSeed(0xA305)
        return column


class ResearchHybrid:
    prefilled_type = PrefilledFallback

    def __init__(self, checkpoint, device):
        self.checkpoint = checkpoint
        self.device = device
        self.active = None

    def bind_env(self, env):
        self.env = env

    @property
    def action_mode(self):
        return getattr(self.active, "action_mode", "joint_position")

    def reset(self, context):
        self.close()
        instruction = " ".join(context.task.casefold().split())
        if "partially filled target box" in instruction:
            config = load_config(resource_root() / "configs/cookie_batch.yaml")
            weights = Path(os.environ["A3_PREFILLED_TARGET_WEIGHTS"])
            self.active = self.prefilled_type(config, weights)
        else:
            self.active = StandardWithSourceSelection(self.checkpoint, self.device)
            self.active.bind_env(self.env)
        self.active.reset(context)

    @property
    def finished(self):
        return self.active is not None and self.active.finished

    @property
    def policy(self):
        if isinstance(self.active, PrefilledFallback):
            return self.active.transfer
        return self.active.policy

    def act(self, observation, task=""):
        return self.active.act(observation, task)

    def close(self):
        if self.active is not None:
            self.active.close()
