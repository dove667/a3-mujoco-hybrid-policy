"""Assign sparse packets to full target columns when the plan ends with one piece."""

import numpy as np
import whole_packet_policy

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from sparse_source_clearance import SparseSourceClearance
from variable_packet_controller import nominal_target_grid


def choose_target_columns(operations, rows_per_column):
    """Minimize far-source-to-far-target moves, with the native plan as a tie-break."""
    assignments = {0: (0, 0, ())}
    total_count = 0
    for operation in operations:
        total_count += operation["count"]
        updated = {}
        for filled_near, (far_moves, changed, choice) in assignments.items():
            for column in (0, 1):
                near = filled_near + (operation["count"] if column == 0 else 0)
                if max(near, total_count - near) > rows_per_column:
                    continue
                rank = (
                    far_moves + int(column == 1 and operation["source"]["column"] == 4),
                    changed + int(column != operation["target_column"]),
                    (*choice, column),
                )
                if near not in updated or rank < updated[near]:
                    updated[near] = rank
        assignments = updated
    winner = assignments.get(rows_per_column)
    original = tuple(operation["target_column"] for operation in operations)
    return original if winner is None else winner[-1]


class SparseTargetLaneAssignment(SparseSourceClearance):
    def start(self, observation):
        native = whole_packet_policy.choose_whole_operations

        def choose(control, presence, scene, emit=None):
            operations, reason = native(control, presence, scene, emit)
            if (not operations or operations[-1]["count"] != 1
                    or np.count_nonzero(np.asarray(presence) >= .95) != 20):
                return operations, reason
            grid = nominal_target_grid(control)
            if grid.shape[:2] != (2, 10) or sum(op["count"] for op in operations) != 20:
                return operations, reason
            original = tuple(op["target_column"] for op in operations)
            columns = choose_target_columns(operations, grid.shape[1])
            if columns == original:
                return operations, reason
            offsets = [0, 0]
            reassigned = []
            for operation, column in zip(operations, columns):
                first = offsets[column]
                offsets[column] += operation["count"]
                rows = list(range(first, offsets[column]))
                reassigned.append({
                    **operation, "target_column": column, "target_rows": rows,
                    "center_local": grid[column, rows].mean(axis=0).tolist(),
                })
            self.events.append({
                "event": "assign_sparse_packets_by_source_and_target_column",
                "original_target_columns": list(original),
                "target_columns": list(columns),
                "source_columns": [op["source"]["column"] for op in operations],
                "packet_counts": [op["count"] for op in operations],
            })
            return reassigned, reason

        whole_packet_policy.choose_whole_operations = choose
        try:
            super().start(observation)
        finally:
            whole_packet_policy.choose_whole_operations = native


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTargetLaneAssignment)
