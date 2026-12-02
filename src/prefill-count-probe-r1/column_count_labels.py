"""Exact offline count supervision; never part of a model input."""


def offline_column_counts(row):
    scenario = row["reset_metadata"].get("scenario") or {}
    if (
        row["offline_labels"]["capacity"] != 10
        or len(scenario.get("initial_target_bin_poses", [None])) != 1
    ):
        return None
    slots = scenario.get("prefilled_slot_ids", [])
    if len(slots) != len(set(slots)) or any(
        type(i) is not int or i not in range(10) for i in slots
    ):
        raise ValueError("Require unique valid small-box slots")
    if "initial_target_counts" in scenario and scenario["initial_target_counts"] != [
        len(slots)
    ]:
        raise ValueError("Occupied-slot identities and initial count disagree")
    return tuple(sum(slot % 2 == column for slot in slots) for column in (0, 1))
