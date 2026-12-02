"""Apply a public occupancy plan before the first small-controller motor action."""


def apply_half_filled_plan(control, plan):
    occupied = plan["occupied_column"]
    empty = plan["empty_column"]
    expected = [0 if i == occupied else 5 for i in range(2)]
    if occupied not in (0, 1) or empty != 1 - occupied or plan["planned_counts"] != expected:
        raise ValueError("Require one occupied and one empty five-slot column")
    if (control.is_2x10 or control.total_steps != 0 or control.stage != "SELECT"
            or control.batch_index != 0 or control.completed_indices
            or list(control.batch_sizes) != [5, 5] or len(control.batch_ledger) != 2
            or any(entry["attempts"] or entry["state"] != "planned" for entry in control.batch_ledger)):
        return False
    control.batch_sizes = expected
    control.batch_ledger[occupied].update(
        planned_count=0, planned_indices=[], state="skipped", skipped_by_public_occupancy=True)
    control._skip_zero_batches()
    control._stage_batch = control.batch_index
    return True
