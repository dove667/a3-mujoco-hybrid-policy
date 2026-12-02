"""Split an ungrasped five-cookie reservation using fresh public source scores."""

import numpy as np

from variable_source_packets import select_variable_packets


def propose_split(operations, batch_index, grid, presence, upright, threshold=.95):
    """Return two replacements that preserve the current destination and other reservations."""
    operation = operations[batch_index]
    if operation["count"] != 5 or len(operation["target_rows"]) != 5:
        return None

    scores = np.asarray([presence, upright], dtype=float)
    if (scores.shape != (2, 80) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Expected eighty finite public occupancy and posture scores")
    scores = scores.min(axis=0)
    reserved = {index for item in operations for index in item["source"]["indices"]}
    scores[list(reserved)] = 0
    packets = select_variable_packets(scores, 5, threshold)
    if len(packets) != 2:
        return None

    column = operation["target_column"]
    rows = operation["target_rows"]
    position = 0
    result = []
    for packet in packets:
        count = packet["count"]
        destination = rows[position:position + count]
        source = {key: packet[key] for key in ("column", "start", "indices", "confidence")}
        result.append({
            "source": source, "count": count, "target_index": operation["target_index"],
            "target_column": column, "target_rows": destination,
            "center_local": grid[column, destination].mean(axis=0).tolist(),
        })
        position += count
    return result
