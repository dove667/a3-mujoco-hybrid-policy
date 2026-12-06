"""Choose an exact number of disjoint five-cookie windows using RGB confidence."""

import numpy as np

COLUMN_ORDER = (2, 3, 1, 4)
COLUMN_RANK = {column: rank for rank, column in enumerate(COLUMN_ORDER)}


def signature(groups):
    return tuple((COLUMN_RANK[g["column"]], g["start"]) for g in groups)


def better(current, candidate):
    if current is None or candidate[0] > current[0] + 1e-12:
        return candidate
    if abs(candidate[0] - current[0]) <= 1e-12 and signature(candidate[1]) < signature(
        current[1]
    ):
        return candidate
    return current


def column_options(values, column, limit, threshold):
    # Forward interval DP keeps exact packet counts even when the best-looking
    # middle window would block two neighboring complete packets.
    table = [[None] * (limit + 1) for _ in range(21)]
    table[0][0] = (0.0, [])
    for position in range(21):
        for count in range(limit + 1):
            previous = table[position][count]
            if previous is None:
                continue
            if position < 20:
                table[position + 1][count] = better(
                    table[position + 1][count], previous
                )
            if position > 15 or count == limit:
                continue
            segment = values[position : position + 5]
            confidence = float(segment.min())
            if confidence < threshold:
                continue
            indices = list(
                range((column - 1) * 20 + position, (column - 1) * 20 + position + 5)
            )
            group = dict(
                column=column,
                start=position,
                indices=indices,
                count=5,
                confidence=confidence,
            )
            # Saturated logits should not reorder source windows due to
            # insignificant floating point differences near probability1.
            score = float(np.log(np.minimum(segment, 0.999)).sum())
            candidate = (previous[0] + score, previous[1] + [group])
            table[position + 5][count + 1] = better(
                table[position + 5][count + 1], candidate
            )
    return table[20]


def select_confident_packets(probability, packets, threshold=0.95):
    values = np.asarray(probability, dtype=float)
    if (
        values.shape != (80,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or type(packets) is not int
        or not 1 <= packets <= 16
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Require80 RGB probabilities and a positive exact packet count"
        )
    best = {0: (0.0, [])}
    for column in COLUMN_ORDER:
        options = column_options(
            values[(column - 1) * 20 : column * 20], column, min(packets, 4), threshold
        )
        updated = {}
        for used, previous in best.items():
            for count, option in enumerate(options):
                if option is None or used + count > packets:
                    continue
                candidate = (previous[0] + option[0], previous[1] + option[1])
                updated[used + count] = better(updated.get(used + count), candidate)
        best = updated
    return best[packets][1] if packets in best else []
