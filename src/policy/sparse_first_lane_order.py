"""Start a sparse small-box column with a corroborated singleton."""

import os

import numpy as np
import variable_fill_policy

from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from small_sparse_singleton_descent import SmallSparseSingletonDescent
from upright_grid_runtime import UprightGridReader
from variable_packet_controller import nominal_target_grid


def reorder_first_lane(operations, grid, conditional, independent):
    first, single = operations[:2]
    first_slots = first["source"]["indices"]
    slot, = single["source"]["indices"]
    if (not np.isfinite(conditional).all() or not np.isfinite(independent).all()
            or not any(conditional[i] < .85 and independent[i] < .90 for i in first_slots)
            or conditional[slot] < .99 or independent[slot] < .95):
        return operations
    column = first["target_column"]
    singleton_rows, group_rows = [0], list(range(1, 5))
    return [
        {**single, "target_rows": singleton_rows, "center_local": grid[column, 0].tolist()},
        {**first, "target_rows": group_rows, "center_local": grid[column, group_rows].mean(axis=0).tolist()},
        *operations[2:],
    ]


class SparseFirstLaneOrder(SmallSparseSingletonDescent):
    def start(self, observation):
        original = variable_fill_policy.install_packet_operations

        def install(control, operations, *, max_steps, initial_occupied_count=0, emit=lambda event: None):
            reordered, posture = self.review_first_lane(control, operations, initial_occupied_count, observation)
            adapter = original(control, reordered, max_steps=max_steps,
                               initial_occupied_count=initial_occupied_count, emit=emit)
            if reordered is not operations:
                self.emit_neural({"event": "start_sparse_lane_with_corroborated_singleton",
                                  "previous_slots": list(operations[0]["source"]["indices"]),
                                  "first_slots": list(reordered[0]["source"]["indices"]), **posture})
            return adapter

        variable_fill_policy.install_packet_operations = install
        try:
            super().start(observation)
        finally:
            variable_fill_policy.install_packet_operations = original

    @staticmethod
    def review_first_lane(control, operations, initial_count, observation):
        if (initial_count or len(control.slots) != 10 or not operations or len(operations) < 3
                or sum(op["count"] for op in operations) != 10):
            return operations, {}
        first, single = operations[:2]
        if (first["count"] != 4 or single["count"] != 1
                or first["target_index"] != single["target_index"]
                or first["target_column"] != single["target_column"]
                or first["target_rows"] != [0, 1, 2, 3] or single["target_rows"] != [4]
                or min(op["source"]["confidence"] for op in (first, single)) < .95):
            return operations, {}
        conditional = ConditionalPostureReader(os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"],
                                              os.environ["A3_SOURCE_GRID_WEIGHTS"]).read(observation)
        slots = first["source"]["indices"]
        slot, = single["source"]["indices"]
        if min(conditional[slots]) >= .85 or conditional[slot] < .99:
            return operations, {}
        independent = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"]).read(observation)
        return reorder_first_lane(operations, nominal_target_grid(control), conditional, independent), {
            "previous_conditional_upright": conditional[slots].tolist(),
            "previous_independent_upright": independent[slots].tolist(),
            "singleton_conditional_upright": float(conditional[slot]),
            "singleton_independent_upright": float(independent[slot]),
        }


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseFirstLaneOrder)
