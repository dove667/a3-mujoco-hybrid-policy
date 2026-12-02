"""Compare RGB grid X bounds and descent scope in isolated native processes."""

import json
import os

import evaluate_two10_column_anchor as anchored
import numpy as np
from final_action_recording import install_final_action_recording
from grid_runtime import SourceGridReader
from occupancy_planning_policy import make_candidate as make_occupancy_candidate
from source_x_bound import bound_scene_x, grid_group_xy
from v10_leaves_17e0363838a9.two10_inner.rule_controller import PAD_OFFSET
from visual_regrasp_goal import PITCH_M


class GridSourceAnchor:
    def __init__(self, config, weights):
        del config, weights
        self.reader = SourceGridReader(os.environ["A3_SOURCE_GRID_WEIGHTS"])

    def read(self, observation):
        self.endpoints = self.reader.read(observation)
        print(json.dumps({"event": "large_initial_rgb_grid_anchor",
                          "endpoints": self.endpoints.tolist()}), flush=True)

    def group_xy(self, column, start, count):
        return grid_group_xy(self.endpoints, column, start, count, PITCH_M)


def make_bounded_policy(half_width, include_descent):
    stages = set(anchored.AnchoredInner.SOURCE_STAGES)
    if include_descent:
        stages.add("DESCEND")

    def estimate_with_grid_bound(self, observation, request):
        scene = self.original_estimate(observation, request)
        if request["stage"] not in stages or request["count"] < 1:
            return scene
        anchor_x, _ = self.anchor.group_xy(request["source_column"],
                                         request["source_start_index"], request["count"])
        wrist, rotation = self.policy.active.controller._snapshot_pose(observation)
        shift = bound_scene_x(scene, anchor_x, half_width, wrist + rotation @ PAD_OFFSET)
        key = request["batch_index"], request["stage"]
        if shift > 0 and key not in self.anchored_batches:
            self.anchored_batches.add(key)
            print(json.dumps({"event": "large_rgb_source_x_bound", "step": len(self.trace),
                              "batch": key[0], "stage": key[1], "anchor_x_m": float(anchor_x),
                              "half_width_m": half_width, "adjustment_mm": shift * 1000}), flush=True)
        return scene

    # Each native case is a separate process. Frozen source files remain unchanged.
    anchored.LearnedSourceAnchor = GridSourceAnchor
    anchored.AnchoredInner.estimate_with_anchor = estimate_with_grid_bound
    return install_final_action_recording(make_occupancy_candidate())


def make_grid8_early():
    return make_bounded_policy(.008, False)


def make_grid3_early():
    return make_bounded_policy(.003, False)


def make_grid3_descent():
    return make_bounded_policy(.003, True)


def make_baseline():
    return install_final_action_recording(make_occupancy_candidate())
