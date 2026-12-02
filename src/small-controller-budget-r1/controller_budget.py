"""Translate an owned outer action horizon to the controller's local clock."""


def controller_deadline(inner_steps, outer_steps, horizon):
    if inner_steps < 0 or outer_steps < 0 or horizon <= 0:
        raise ValueError("Action clocks must be nonnegative and horizon positive")
    return int(inner_steps) + max(0, int(horizon) - int(outer_steps))
