"""Check that a post-release vacancy proposal still matches the native plan."""

from math import isfinite

from source_vacancy_confirmation import COLUMN_SIZE


def validated_update(control, event, pads):
    """Return the checked replacement groups without mutating the controller."""
    proposal = event.get("proposed_local_shift")
    if (not event.get("release_verified") or proposal is None
            or control.stage != "SELECT" or control.batch_index != 1
            or control.current_report is not None or control.remaining_steps < 300
            or getattr(control, "_carrying_recovery", False)
            or getattr(control, "_source_view_active_packet", None) is not None
            or len(pads) != 2 or any(not isfinite(value) for value in pads) or max(pads) >= .12):
        return None
    plan = [list(entry["planned_indices"]) for entry in control.batch_ledger]
    if plan != event["current_public_reservations"]:
        return None
    column = event["source_column"]
    if not 1 <= column <= 4 or not proposal["reservations"]:
        return None
    start = (column - 1) * COLUMN_SIZE
    count = len(proposal["reservations"])
    if count >= len(plan):
        return None
    consumed = [start + slot for slot in proposal["vacant"]]
    if not consumed or len(consumed) != len(plan[0]):
        return None
    offset = consumed[0] - plan[0][0]
    if abs(offset) != 1:
        return None
    forbidden = set(control.completed_indices) | set(consumed)
    for packet in plan[count + 1:]:
        forbidden.update(packet)
    groups = {}
    for batch, local in enumerate(proposal["reservations"], start=1):
        entry = control.batch_ledger[batch]
        new_slots = [start + slot for slot in local]
        if (entry["state"] != "planned" or len(new_slots) != entry["planned_count"]
                or any(entry.get(field) for field in (
                    "held_indices", "taken_indices", "placed_indices",
                    "extracted_candidate_indices", "recovery_indices",
                ))
                or any(not 0 <= slot < COLUMN_SIZE for slot in local)
                or new_slots != [slot + offset for slot in plan[batch]]
                or forbidden.intersection(new_slots)):
            return None
        groups[batch] = {"column": column, "start": local[0], "indices": new_slots}
        forbidden.update(new_slots)
    return groups
