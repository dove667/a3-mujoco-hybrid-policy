"""Preserve variable admission while assigning selected packets without cuts."""

import numpy as np
from stable_packet_order import stable_packet_order
from variable_fill_gate import choose_variable_operations
from variable_packet_controller import nominal_target_grid
from variable_source_packets import select_variable_packets


def choose_stable_operations(control, presence, scene, emit=None):
    original, reason = choose_variable_operations(control, presence, scene)
    if original is None:
        return original, reason
    grid = nominal_target_grid(control)
    rows = grid.shape[1]
    packets = select_variable_packets(presence, 2 * rows, 0.95)
    order = stable_packet_order([p["count"] for p in packets], [rows, rows])
    if order is None or len(original) == len(packets):
        return original, reason

    operations = []
    column, offset = 0, 0
    for index in order:
        packet = packets[index]
        count, ids = packet["count"], packet["indices"]
        target_rows = list(range(offset, offset + count))
        if offset + count > rows:
            raise ValueError("Whole packet crosses target column")
        operations.append(
            {
                "source": {
                    "column": packet["column"],
                    "start": packet["start"],
                    "indices": list(ids),
                    "confidence": float(np.asarray(presence)[ids].min()),
                },
                "count": count,
                "target_index": 0,
                "target_column": column,
                "target_rows": target_rows,
                "center_local": grid[column, target_rows].mean(axis=0).tolist(),
            }
        )
        offset += count
        if offset == rows:
            column += 1
            offset = 0
    original_ids = sorted(i for op in original for i in op["source"]["indices"])
    new_ids = sorted(i for op in operations for i in op["source"]["indices"])
    if column != 2 or offset or original_ids != new_ids:
        raise ValueError("Whole source/target conservation failed")
    if emit is not None:
        emit(
            {
                "event": "public_whole_packet_order",
                "old_operations": len(original),
                "new_operations": len(operations),
                "selected_packet_order": order,
                "order_preference": "Earliest feasible original source prefix",
                "source_indices_before": [op["source"]["indices"] for op in original],
                "source_indices_after": [op["source"]["indices"] for op in operations],
                "input_contract": "Same public RGB source inventory and empty-target admission; unchanged nominal destination grid",
            }
        )
    return operations, reason
