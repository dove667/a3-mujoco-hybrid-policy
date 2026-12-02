"""Offline labels for a shared public-image occupancy classifier."""


def reset_occupancy_class(row):
    slots = set(row["reset_metadata"].get("scenario", {}).get("prefilled_slot_ids", []))
    if not slots:
        return 0
    if row["offline_labels"]["capacity"] == 10:
        for column in (0, 1):
            if slots == set(range(column, 10, 2)):
                return column + 1
    return 3
