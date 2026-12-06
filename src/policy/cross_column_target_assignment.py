"""Give the farther of two source packets the nearer column of an empty small box."""

import variable_fill_policy

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from terminal_source_gap import TerminalSourceGap
from variable_packet_controller import nominal_target_grid


def assign_small_box_columns(operations, grid):
    """Swap target reservations when the second, far-source packet can use column zero."""
    if operations is None or len(operations) != 2 or grid.shape[:2] != (2, 5):
        return operations
    first, second = operations
    if (
        [op["count"] for op in operations] != [5, 5]
        or [op["target_index"] for op in operations] != [0, 0]
        or [op["target_column"] for op in operations] != [0, 1]
        or first["source"]["column"] >= second["source"]["column"]
        or any(op["target_rows"] != list(range(5)) for op in operations)
    ):
        return operations
    return [
        {**op, "target_column": column, "center_local": grid[column].mean(axis=0).tolist()}
        for op, column in zip(operations, (1, 0), strict=True)
    ]


class CrossColumnTargetAssignment(TerminalSourceGap):
    small_target_swap_control = None

    def start(self, observation):
        self.small_target_swap_control = None
        native = variable_fill_policy.install_packet_operations

        def install(control, operations, *, max_steps, initial_occupied_count=0, emit=lambda event: None):
            reassigned = operations
            if initial_occupied_count == 0 and len(operations) == 2:
                reassigned = assign_small_box_columns(operations, nominal_target_grid(control))
            adapter = native(
                control, reassigned, max_steps=max_steps,
                initial_occupied_count=initial_occupied_count, emit=emit,
            )
            if reassigned is not operations:
                self.small_target_swap_control = control
                self.events.append({
                    "event": "assign_far_source_packet_to_near_target_column",
                    "source_columns": [op["source"]["column"] for op in operations],
                    "target_columns": [op["target_column"] for op in adapter.operations],
                })
            return adapter

        variable_fill_policy.install_packet_operations = install
        try:
            super().start(observation)
        finally:
            variable_fill_policy.install_packet_operations = native


def make_candidate():
    install_base_geometry_hook()
    return configured(CrossColumnTargetAssignment)
