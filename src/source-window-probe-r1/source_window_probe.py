"""Joint five-position source labels and public window-plan decoding."""

import numpy as np


def window_targets(mask):
    value = np.asarray(mask)
    if value.shape != (80,) or not np.isin(value, [0, 1]).all():
        raise ValueError("Require eighty binary offline source labels")
    return np.array(
        [
            value[column * 20 + start : column * 20 + start + 5].all()
            for column in range(4)
            for start in range(16)
        ],
        dtype=np.float32,
    )


def select_windows(probability, packets, threshold=0.95):
    values = np.asarray(probability)
    if (
        values.shape != (64,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or type(packets) is not int
        or not 1 <= packets <= 16
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Require64 joint window probabilities and a valid packet budget"
        )
    selected, used = [], set()
    for column in [1, 2, 0, 3]:
        for start in range(16):
            confidence = float(values[column * 16 + start])
            indices = list(range(column * 20 + start, column * 20 + start + 5))
            if confidence >= threshold and not used.intersection(indices):
                selected.append(
                    dict(
                        column=column + 1,
                        start=start,
                        indices=indices,
                        count=5,
                        confidence=confidence,
                    )
                )
                used.update(indices)
                if len(selected) == packets:
                    return selected
    return []
