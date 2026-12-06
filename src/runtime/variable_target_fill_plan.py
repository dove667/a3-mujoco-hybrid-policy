"""Assign RGB-supported source packets to contiguous observed target vacancies."""

import numpy as np
from variable_source_packets import select_variable_packets


def _target_runs(targets, threshold):
    runs, unknown = [], 0
    for target_index, target in enumerate(targets):
        occupancy = np.asarray(target["occupancy"], dtype=float)
        centers = np.asarray(target["centers_local"], dtype=float)
        if (
            occupancy.ndim != 2
            or occupancy.shape[0] != 2
            or occupancy.shape[1] < 1
            or not np.isfinite(occupancy).all()
            or np.any((occupancy < 0) | (occupancy > 1))
            or centers.shape != (*occupancy.shape, 3)
            or not np.isfinite(centers).all()
        ):
            raise ValueError(
                "Require finite two-column target probabilities and local XYZ centers"
            )
        empty = occupancy <= 1 - threshold
        unknown += int(((occupancy > 1 - threshold) & (occupancy < threshold)).sum())
        for column, row_mask in enumerate(empty):
            rows = np.flatnonzero(row_mask)
            for segment in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
                if len(segment):
                    runs.append((target_index, column, segment.tolist(), centers))
    return runs, unknown


def plan_fill_operations(probability, targets, threshold=0.95):
    """Reserve each source once and fill only observed empty contiguous target slots.

    Target coordinates belong to each detected box's local frame. The runtime
    controller must transform them using its public visual box-pose estimate.
    Unknown target locations remain unresolved, including after known vacancies
    have been assigned. No operation is a physical placement confirmation.
    """
    if not 0.5 < threshold < 1:
        raise ValueError("Require a probability threshold above0.5 and below1")
    values = np.asarray(probability, dtype=float)
    if (
        values.shape != (80,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError("Require eighty finite source probabilities")
    if not targets:
        return {
            "status": "needs_target_observation",
            "operations": [],
            "known_empty_slots": 0,
            "unknown_target_slots": 0,
            "observed_full": False,
        }
    runs, unknown = _target_runs(targets, threshold)
    needed = sum(len(run[2]) for run in runs)
    result = {
        "status": "ready",
        "operations": [],
        "known_empty_slots": needed,
        "unknown_target_slots": unknown,
        "observed_full": False,
    }
    if not needed:
        result["status"] = "needs_target_observation" if unknown else "observed_full"
        result["observed_full"] = not bool(unknown)
        return result
    if needed > 80:
        result["status"] = "insufficient_source"
        return result
    packets = select_variable_packets(values, needed, threshold)
    if not packets:
        result["status"] = "insufficient_source"
        return result
    packet_index, packet_offset = 0, 0
    for target_index, column, rows, centers in runs:
        row_offset = 0
        while row_offset < len(rows):
            packet = packets[packet_index]
            count = min(len(rows) - row_offset, packet["count"] - packet_offset)
            ids = packet["indices"][packet_offset : packet_offset + count]
            destination_rows = rows[row_offset : row_offset + count]
            result["operations"].append(
                {
                    "source": {
                        "column": packet["column"],
                        "start": ids[0] % 20,
                        "indices": list(ids),
                        "confidence": float(values[ids].min()),
                    },
                    "count": count,
                    "target_index": target_index,
                    "target_column": column,
                    "target_rows": destination_rows,
                    "center_local": centers[column, destination_rows]
                    .mean(axis=0)
                    .tolist(),
                }
            )
            packet_offset += count
            row_offset += count
            if packet_offset == packet["count"]:
                packet_index += 1
                packet_offset = 0
    if packet_index != len(packets) or packet_offset:
        raise ValueError("Source-to-target quantity conservation failed")
    return result
