"""Retarget the final packet to another publicly observed source window."""

import json


def choose_alternative(original_column, readings):
    candidates = [row for row in readings if row["column"] in (2, 3)
                  and row["column"] != original_column and row["start"] == 0
                  and row["state"] == "present" and row["count_interval"] == [5, 5]
                  and row["confidence"] >= 0.65 and len(row["indices"]) == 5]
    return max(candidates, key=lambda row: row["confidence"]) if candidates else None


def install_alternative(control, group):
    if list(control.batch_sizes) != [5, 5, 5, 5]:
        return False
    original_column = control.source_column
    already_planned = {index for row in control.batch_ledger[:3] for index in row["planned_indices"]}
    if already_planned.intersection(group["indices"]):
        raise ValueError("Alternative source must not overlap earlier packets")
    control.batch_ledger[3]["planned_indices"] = list(group["indices"])
    base_request = control.perception_request
    logged = False

    def request():
        nonlocal logged
        batch = control.batch_index
        if batch == 3:
            control.source_column = group["column"]
        elif batch < 3:
            control.source_column = original_column
        result = base_request()
        if batch == 3:
            result["source_column"] = group["column"]
            result["source_start_index"] = group["start"]
            result["planned_indices"] = list(control.batch_ledger[3]["planned_indices"])
            result["requested_indices"] = list(control.batch_ledger[3]["planned_indices"])
            if not logged:
                logged = True
                print(json.dumps({
                    "event": "retarget_final_source_window", "step": control.total_steps,
                    "batch": batch, "original_column": original_column, "new_column": group["column"],
                    "new_start": group["start"], "indices": list(group["indices"]),
                    "initial_public_presence_confidence": group["confidence"],
                }), flush=True)
        return result

    control.perception_request = request
    return True
