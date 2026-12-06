"""Plan four complete public source packets for a confidently empty large target."""

import numpy as np
from confidence_source_windows import select_confident_packets
from variable_packet_controller import nominal_target_grid
from variable_target_fill_plan import plan_fill_operations


def choose_large_sparse_complete_plan(control, presence, scene):
    grid = nominal_target_grid(control)
    capacity = grid.shape[0] * grid.shape[1]
    probability = np.asarray(presence, dtype=float)
    if (probability.shape != (80,) or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Require eighty public source probabilities")
    if capacity != 20 or int((probability <= .05).sum()) < 16:
        return None, "retain_dense_or_small_route"
    if scene["instance_count"] != 1 or scene["count_probability"] < .95:
        return None, "target_instance_unresolved"
    target = scene["instances"][0]
    if target["desired_count_prediction"] != 20 or target["desired_count_probability"] < .95:
        return None, "target_capacity_unresolved"
    occupancy = np.asarray(target["occupied_slot_probabilities"], dtype=float)
    if (occupancy.shape != (20,) or not np.isfinite(occupancy).all()
            or np.any((occupancy < 0) | (occupancy > 1))):
        raise ValueError("Require twenty public target slot probabilities")
    if np.any(occupancy > .05):
        return None, "target_not_confidently_empty"
    if not select_confident_packets(probability, 4, .95):
        return None, "no_four_complete_source_packets"
    result = plan_fill_operations(probability, [{
        "occupancy": occupancy.reshape(-1, 2).T, "centers_local": grid}])
    if (result["status"] != "ready" or result["unknown_target_slots"]
            or [op["count"] for op in result["operations"]] != [5, 5, 5, 5]):
        return None, "no_four_complete_explicit_operations"
    return result["operations"], "confident_large_sparse_complete_source_route"
