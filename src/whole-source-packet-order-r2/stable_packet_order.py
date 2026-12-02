"""Fit whole packets while retaining the earliest feasible original source order."""

from functools import cache


def stable_packet_order(lengths, capacities):
    """Return original packet indices in an exact whole-packet assignment.

    Source inventory and destination capacities stay fixed. A None result lets
    the caller retain its existing split-packet fallback.
    """
    if (
        not lengths
        or not capacities
        or any(type(n) is not int or not 1 <= n <= 5 for n in lengths)
        or any(type(n) is not int or not 1 <= n <= 80 for n in capacities)
        or sum(lengths) != sum(capacities)
        or sum(lengths) > 80
    ):
        raise ValueError("Require equal source/target quantities up to80, packets1..5")

    run, space = 0, capacities[0]
    original_fits = True
    for length in lengths:
        if length > space:
            original_fits = False
            break
        space -= length
        if not space:
            run += 1
            space = capacities[run] if run < len(capacities) else 0
    if original_fits:
        return list(range(len(lengths)))

    counts = tuple(lengths.count(size) for size in range(1, 6))
    positions = [
        [i for i, length in enumerate(lengths) if length == size]
        for size in range(1, 6)
    ]

    @cache
    def assign(run_index, space, remaining):
        if run_index == len(capacities):
            return () if not any(remaining) else None
        if not space:
            next_run = run_index + 1
            next_space = capacities[next_run] if next_run < len(capacities) else 0
            return assign(next_run, next_space, remaining)
        choices = [
            size for size in range(1, 6) if remaining[size - 1] and size <= space
        ]
        choices.sort(
            key=lambda size: positions[size - 1][counts[size - 1] - remaining[size - 1]]
        )
        for size in choices:
            if size > space or not remaining[size - 1]:
                continue
            rest = list(remaining)
            rest[size - 1] -= 1
            tail = assign(run_index, space - size, tuple(rest))
            if tail is not None:
                return (size,) + tail
        return None

    ordered_lengths = assign(0, capacities[0], counts)
    if ordered_lengths is None:
        return None
    by_length = {
        size: iter([i for i, length in enumerate(lengths) if length == size])
        for size in range(1, 6)
    }
    return [next(by_length[size]) for size in ordered_lengths]
