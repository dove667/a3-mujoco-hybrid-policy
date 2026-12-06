"""Fill publicly inferred empty slots even when complete source packets are available."""

import numpy as np
from variable_packet_controller import nominal_target_grid
from variable_target_fill_plan import plan_fill_operations


def plan_nonempty_target(control, presence, scene):
    grid = nominal_target_grid(control)
    capacity = grid.shape[0] * grid.shape[1]
    if scene["instance_count"] != 1 or scene["count_probability"] < .95:
        return None, 0, "target_instance_unresolved"
    target = scene["instances"][0]
    if (target["desired_count_prediction"] != capacity
            or target["desired_count_probability"] < .95):
        return None, 0, "target_capacity_unresolved"
    occupancy = np.asarray(target["occupied_slot_probabilities"], dtype=float)
    if (occupancy.shape != (20,) or not np.isfinite(occupancy).all()
            or np.any((occupancy < 0) | (occupancy > 1))):
        raise ValueError("Require20 finite public target occupancy probabilities")
    scores = occupancy[:capacity]
    if np.any((scores > .05) & (scores < .95)):
        return None, 0, "target_slots_unresolved"
    initial_count = int((scores >= .95).sum())
    if not 0 < initial_count < capacity:
        return None, 0, "not_a_partial_nonempty_target"
    result = plan_fill_operations(presence, [{
        "occupancy": scores.reshape(-1, 2).T,
        "centers_local": grid,
    }])
    if (result["status"] != "ready" or result["unknown_target_slots"]
            or sum(op["count"] for op in result["operations"]) != capacity - initial_count):
        return None, 0, "no_complete_remaining_slot_plan"
    return result["operations"], initial_count, "confident_nonempty_target_remaining_slots"
