"""Plan an exact source quantity with disjoint RGB-supported packets of one to five."""

import numpy as np

COLUMN_ORDER = (2, 3, 1, 4)
COLUMN_RANK = {column: rank for rank, column in enumerate(COLUMN_ORDER)}


def _signature(packets):
    return tuple((COLUMN_RANK[p["column"]], p["start"], -p["count"]) for p in packets)


def _better(current, candidate):
    if current is None or len(candidate[1]) < len(current[1]):
        return candidate
    if len(candidate[1]) > len(current[1]):
        return current
    if candidate[0] > current[0] + 1e-12:
        return candidate
    if abs(candidate[0] - current[0]) <= 1e-12 and _signature(
        candidate[1]
    ) < _signature(current[1]):
        return candidate
    return current


def select_variable_packets(probability, required_count, threshold=0.95):
    """Minimize grasps, then maximize capped log presence within the exact quantity."""
    values = np.asarray(probability, dtype=float)
    if (
        values.shape != (80,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or type(required_count) is not int
        or not 1 <= required_count <= 80
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Require80 probabilities, exact integer quantity1..80 and gate0..1"
        )
    order = [
        index
        for column in COLUMN_ORDER
        for index in range((column - 1) * 20, column * 20)
    ]
    ordered = values[order]
    table = [[None] * (required_count + 1) for _ in range(81)]
    table[0][0] = (0.0, [])
    for position in range(80):
        for count in range(required_count + 1):
            previous = table[position][count]
            if previous is None:
                continue
            table[position + 1][count] = _better(table[position + 1][count], previous)
            limit = min(5, 20 - position % 20, required_count - count)
            for length in range(1, limit + 1):
                segment = ordered[position : position + length]
                confidence = float(segment.min())
                if confidence < threshold:
                    break
                first = order[position]
                packet = {
                    "column": first // 20 + 1,
                    "start": first % 20,
                    "indices": list(range(first, first + length)),
                    "count": length,
                    "confidence": confidence,
                }
                score = float(np.log(np.minimum(segment, 0.999)).sum())
                candidate = (previous[0] + score, previous[1] + [packet])
                destination, selected = position + length, count + length
                table[destination][selected] = _better(
                    table[destination][selected], candidate
                )
    selected = table[80][required_count]
    return selected[1] if selected is not None else []
