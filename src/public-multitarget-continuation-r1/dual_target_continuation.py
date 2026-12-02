"""Extend two public target transfers to their remaining nominal columns."""

import copy

import numpy as np
from occupancy_model import confirmed_windows
from v10_leaves_17e0363838a9.two5_inner.rule_controller import RuleController

TARGETS = (0, 1, 0, 1)
COLUMNS = (0, 1, 1, 0)
BASE_PLACE = RuleController._place_pose


def extend_source_groups(original, probability):
    """Keep initial choices and add two disjoint RGB-confirmed five-cookie windows."""
    probability = np.asarray(probability, dtype=float)
    if probability.shape != (80,) or not np.isfinite(probability).all():
        raise ValueError("Require eighty finite public source probabilities")
    if len(original) != 2 or any(len(g["indices"]) != 5 for g in original):
        return None
    used = {i for g in original for i in g["indices"]}
    if len(used) != 10:
        return None
    result = copy.deepcopy(original)
    candidates = confirmed_windows(probability, 5, 0.95)
    for column in (2, 3, 1, 4):
        for group in sorted(
            (g for g in candidates if g["column"] == column), key=lambda g: g["start"]
        ):
            if not used.intersection(group["indices"]):
                result.append(copy.deepcopy(group))
                used.update(group["indices"])
                if len(result) == 4:
                    return result
    return None


class LocalColumnView:
    """Expose a placement column while writes update the original controller geometry."""

    def __init__(self, control, column):
        object.__setattr__(self, "_control", control)
        object.__setattr__(self, "batch_index", column)

    def __getattr__(self, name):
        return getattr(self._control, name)

    def __setattr__(self, name, value):
        setattr(self._control, name, value)


def local_column_place(control, scene, clearance=0.0):
    columns = getattr(control, "public_target_columns", None)
    if columns is None:
        return BASE_PLACE(control, scene, clearance)
    if control.is_2x10 or control.batch_index not in range(4):
        raise ValueError(
            "Local-column geometry requires the registered small-box schedule"
        )
    return BASE_PLACE(
        LocalColumnView(control, columns[control.batch_index]), scene, clearance
    )


def install_base_geometry_hook():
    """Install before factories capture the base method in existing geometry wrappers."""
    if RuleController._place_pose not in (BASE_PLACE, local_column_place):
        raise ValueError("Unexpected existing small-controller geometry hook")
    RuleController._place_pose = local_column_place


def install_continuation(control, groups):
    if (
        control.is_2x10
        or control.total_steps != 0
        or control.stage != "SELECT"
        or control.batch_index != 0
        or control.batch_sizes != [5, 5]
        or len(control.batch_ledger) != 2
        or len(groups) != 4
        or any(e["attempts"] or e["state"] != "planned" for e in control.batch_ledger)
    ):
        return False
    indices = [i for g in groups for i in g["indices"]]
    if len(indices) != 20 or len(set(indices)) != 20:
        raise ValueError("Require four disjoint five-cookie source windows")
    for entry, group in zip(control.batch_ledger, groups[:2]):
        if entry["planned_indices"] != group["indices"]:
            raise ValueError("Original source plan must remain unchanged")
    template = copy.deepcopy(control.batch_ledger[0])
    for batch, group in enumerate(groups[2:], 2):
        control.batch_ledger.append(
            {
                **copy.deepcopy(template),
                "batch_index": batch,
                "planned_indices": list(group["indices"]),
            }
        )
    control.batch_sizes = [5] * 4
    control.public_target_columns = COLUMNS
    original_request = control.perception_request

    def request():
        value = original_request()
        batch = min(control.batch_index, 3)
        target = TARGETS[batch]
        value.update(
            target_column=COLUMNS[batch], expected_target_count=5 if batch < 2 else 10
        )
        value["placed_bounds_by_batch"] = [
            {**entry, "target_column": COLUMNS[entry["batch_index"]]}
            for entry in value["placed_bounds_by_batch"]
            if entry["batch_index"] in range(4)
            and TARGETS[entry["batch_index"]] == target
        ]
        return value

    def placement_state(scene):
        placement = scene.get("placement") or {}
        state = str(placement.get("state", "unknown"))
        if float(placement.get("confidence", 0.0) or 0.0) < 0.6 or state not in (
            "valid",
            "invalid",
        ):
            return "unknown", placement
        if state == "valid":
            count = placement.get("count")
            if (
                count is None
                or float(placement.get("count_confidence", 0.0) or 0.0) < 0.6
            ):
                return "unknown", placement
            expected = (
                control.count
                if placement.get("count_scope") == "batch"
                else (5 if control.batch_index < 2 else 10)
            )
            if int(count) != expected:
                return "invalid", {
                    **placement,
                    "reason": "Reliable placement count differs from this target's planned count",
                }
        return state, placement

    control.perception_request = request
    control._placement_state = placement_state
    return True
