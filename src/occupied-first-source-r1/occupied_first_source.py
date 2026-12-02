"""Separate the sole remaining target column from the initial source-window order."""

import copy


def use_first_source_window(control, active):
    if (
        control.is_2x10
        or control.total_steps != 0
        or control.stage != "SELECT"
        or control.batch_sizes != [0, 5]
        or control.batch_index != 1
        or control.completed_indices
        or len(control.batch_ledger) != 2
        or len(active.plan) != 2
        or control.batch_ledger[0]["planned_indices"] != []
        or control.batch_ledger[1]["state"] != "planned"
        or any(e["attempts"] for e in control.batch_ledger)
    ):
        return False
    group = active.plan[0]
    indices = group["indices"]
    if (
        group["column"] not in range(1, 5)
        or group["start"] not in range(16)
        or indices
        != list(
            range(
                (group["column"] - 1) * 20 + group["start"],
                (group["column"] - 1) * 20 + group["start"] + 5,
            )
        )
    ):
        raise ValueError(
            "Require the existing complete public five-position source window"
        )
    active.plan[1] = copy.deepcopy(group)
    control.batch_ledger[1]["planned_indices"] = list(indices)
    control.source_column = group["column"]
    return True
