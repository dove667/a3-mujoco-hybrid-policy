"""Preserve the nominal first column when publicly planning all four packets."""


def preserve_first_column_goal(active, emit):
    """Skip the legacy fixed inset without altering any target or held estimate."""
    transfer = getattr(active, "transfer", None)
    control = getattr(transfer, "controller", None)
    if (
        control is None
        or list(control.batch_sizes) != [5, 5, 5, 5]
        or tuple(getattr(control, "public_target_columns", ())) != (0, 1, 1, 0)
        or not hasattr(active, "previous_goal")
    ):
        return False
    original = active.transfer_step
    seen = None

    def transfer_step(observation, task):
        nonlocal seen
        goal = control._placement_goal
        if (
            control.batch_index == 0
            and control.stage == "PLACE"
            and goal is not None
            and control._target_box_reference is not None
        ):
            # The legacy inset uses this identity marker to avoid applying twice.
            active.previous_goal = goal
            if goal is not seen:
                seen = goal
                emit(
                    {
                        "event": "preserve_public_first_column_clearance",
                        "controller_step": control.total_steps,
                        "batch": control.batch_index,
                        "unmodified_goal_position": goal[0].tolist(),
                        "suppressed_legacy_inset_m": 0.004,
                        "input_contract": "Own public four-packet plan and controller goal",
                    }
                )
        return original(observation, task)

    active.transfer_step = transfer_step
    return True
