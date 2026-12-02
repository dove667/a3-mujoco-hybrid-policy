"""Plan a single remaining packet from confident public slot occupancy."""
import numpy as np


def select_half_filled_plan(prediction, capacity):
    """Support one full five-slot column and one empty column; bypass other layouts."""
    if (capacity != 10 or prediction["instance_count"] != 1
            or len(prediction["instances"]) != 1
            or not np.isfinite(prediction["count_probability"])
            or prediction["count_probability"] < .95):
        return None
    target = prediction["instances"][0]
    if (target["desired_count_prediction"] != 10
            or not np.isfinite(target["desired_count_probability"])
            or target["desired_count_probability"] < .95):
        return None
    probabilities = np.asarray(target["occupied_slot_probabilities"], dtype=float)
    if (probabilities.shape != (20,) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        return None
    # The scene model's nominal slots are interleaved by target column.
    columns = probabilities[:10].reshape(5, 2)
    occupied = [i for i in range(2) if np.min(columns[:, i]) >= .8]
    empty = [i for i in range(2) if np.max(columns[:, i]) <= .2]
    if len(occupied) != 1 or len(empty) != 1 or occupied[0] == empty[0]:
        return None
    counts = [0, 0]
    counts[empty[0]] = 5
    return {
        "occupied_column": occupied[0], "empty_column": empty[0],
        "planned_counts": counts, "public_slot_probabilities": probabilities[:10].tolist(),
        "basis": "One public RGB target instance, goal10, all five occupied>=.8 and all five empty<=.2",
    }
