"""Run the development hybrid under an RGB-selected source-column instruction."""

import json
from dataclasses import replace

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from audit_available_source_columns import read_source_groups
from evaluate_cross_column_snapshot import CrossColumnSnapshot
from instruction_policy import COLUMN
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class SnapshotAvailableSource(CrossColumnSnapshot):
    def reset(self, context):
        self.pending_context = None
        self.resolved_task = context.task
        self.selected_column = None
        self.selection_failed = False
        if "available source columns" not in context.task.lower() or COLUMN.search(context.task):
            super().reset(context)
            return
        self.close()
        self.controller = None
        self.policy = None
        self.pending_context = context
        self.source_vision = VisionEstimator(load_config(resource_root() / "configs/cookie_batch.yaml"))
        self.source_vision.reset(context)

    @property
    def finished(self):
        if self.pending_context is not None:
            return False
        return self.selection_failed or super().finished

    def act(self, observation, task=""):
        if self.pending_context is not None:
            context = self.pending_context
            self.pending_context = None
            readings = read_source_groups(self.source_vision, observation)
            complete = {
                column for column in range(1, 5)
                if all(
                    row["state"] == "present" and row["count_interval"] == [5, 5]
                    for row in readings if row["column"] == column
                )
            }
            if complete:
                self.selected_column = min(complete)
            print(json.dumps({
                "event": "select_available_source", "selected": self.selected_column,
                "complete_columns": sorted(complete),
                "source_groups": [{key: row[key] for key in ("column", "start", "state", "count_interval")}
                                  for row in readings],
            }), flush=True)
            if self.selected_column is None:
                self.selection_failed = True
                return observation["observation.state"].copy()
            self.resolved_task = f"Transfer 10 cookies from source column {self.selected_column} into the target box."
            super().reset(replace(context, task=self.resolved_task))
        return super().act(observation, self.resolved_task)
