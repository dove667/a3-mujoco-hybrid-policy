"""Admit variable packets only from a complete public visual inventory and empty target."""

import numpy as np
from confidence_source_windows import select_confident_packets
from variable_packet_controller import nominal_target_grid
from variable_target_fill_plan import plan_fill_operations


def choose_variable_operations(control, presence, scene):
    grid = nominal_target_grid(control)
    capacity = grid.shape[0] * grid.shape[1]
    if select_confident_packets(presence, capacity // 5, 0.95):
        return None, "complete_fixed_packet_plan_available"
    if scene["instance_count"] != 1 or scene["count_probability"] < 0.90:
        return None, "target_instance_unresolved"
    target = scene["instances"][0]
    if (
        target["desired_count_prediction"] != capacity
        or target["desired_count_probability"] < 0.90
    ):
        return None, "target_capacity_unresolved"
    occupancy = np.asarray(target["occupied_slot_probabilities"], dtype=float)
    if occupancy.shape != (20,) or not np.isfinite(occupancy).all():
        raise ValueError("Require20 finite public target slot probabilities")
    if np.any((occupancy < 0) | (occupancy > 1)):
        raise ValueError("Invalid public target probability")
    if np.any(occupancy[:capacity] > 0.05):
        return None, "target_not_confidently_empty"
    prediction = {
        "occupancy": occupancy[:capacity].reshape(-1, 2).T,
        "centers_local": grid,
    }
    result = plan_fill_operations(presence, [prediction])
    if (
        result["status"] != "ready"
        or result["unknown_target_slots"]
        or sum(op["count"] for op in result["operations"]) != capacity
    ):
        return None, "no_complete_variable_plan"
    return result["operations"], "complete_variable_plan"
