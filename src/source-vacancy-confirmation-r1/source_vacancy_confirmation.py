"""Confirm newly vacant slots on a fixed public grid after a verified release."""

from math import isfinite


COLUMN_SIZE = 20
PRESENT = .95
VACANT = .05


def _valid_scores(scores):
    return len(scores) == COLUMN_SIZE and all(isfinite(value) and 0 <= value <= 1 for value in scores)


def _valid_window(indices):
    return (bool(indices) and all(0 <= index < COLUMN_SIZE for index in indices)
            and tuple(indices) == tuple(range(indices[0], indices[0] + len(indices))))


def confirmed_vacancies(before, after, planned):
    """Return an unambiguous moved packet within one slot of its reservation.

    The caller supplies one fresh pre-extraction read and two post-release reads
    on the same fixed grid, with independently verified extraction count.
    """
    before_step, previous = before
    if len(after) != 2 or not _valid_window(planned) or not _valid_scores(previous):
        return None
    (first_step, first), (second_step, second) = after
    if not before_step < first_step < second_step or not all(map(_valid_scores, (first, second))):
        return None

    baseline_empty = {slot for slot, value in enumerate(previous) if value <= VACANT}
    first_empty = {slot for slot, value in enumerate(first) if value <= VACANT}
    second_empty = {slot for slot, value in enumerate(second) if value <= VACANT}
    if first_empty != second_empty or not baseline_empty <= first_empty:
        return None

    consumed = tuple(sorted(first_empty - baseline_empty))
    if (len(consumed) != len(planned) or not _valid_window(consumed)
            or abs(consumed[0] - planned[0]) > 1):
        return None
    if any(previous[slot] < PRESENT for slot in consumed):
        return None
    return consumed


def shifted_suffix(planned, consumed, upcoming, after, reserved_elsewhere):
    """Return a coherent replacement for consecutive reservations in one column."""
    if not upcoming or not all(map(_valid_window, (planned, consumed, *upcoming))):
        return None
    if len(planned) != len(consumed):
        return None
    offset = consumed[0] - planned[0]
    if abs(offset) != 1 or not set(consumed).intersection(upcoming[0]):
        return None
    previous, *rest = (planned, *upcoming)
    for packet in rest:
        if packet[0] != previous[-1] + 1:
            return None
        previous = packet

    moved = tuple(tuple(slot + offset for slot in packet) for packet in upcoming)
    moved_slots = {slot for packet in moved for slot in packet}
    if not all(map(_valid_window, moved)) or (set(consumed) | set(reserved_elsewhere)) & moved_slots:
        return None
    if len(after) != 2 or after[0][0] >= after[1][0]:
        return None
    for _, scores in after:
        if not _valid_scores(scores) or any(scores[slot] < PRESENT for slot in moved_slots):
            return None
    return moved


class ReleaseVacancyEvidence:
    """Buffer distinct early views until the controller confirms a release."""

    def __init__(self, before, planned):
        self.before = before
        self.planned = planned
        self.frames = []
        self.image_digests = set()

    def record(self, observation, image_digest):
        previous = self.frames[-1][0] if self.frames else self.before[0]
        if image_digest in self.image_digests or observation[0] <= previous:
            return
        self.frames.append((observation[0], tuple(observation[1])))
        self.image_digests.add(image_digest)

    def proposal(self, released, upcoming, reserved_elsewhere):
        if not released:
            return None
        proposal = None
        for first, second in zip(self.frames, self.frames[1:]):
            pair = (first, second)
            consumed = confirmed_vacancies(self.before, pair, self.planned)
            if consumed is None:
                continue
            moved = shifted_suffix(self.planned, consumed, upcoming, pair, reserved_elsewhere)
            if moved is None:
                return None
            if proposal is not None and moved != proposal["reservations"]:
                return None
            if proposal is None:
                proposal = {"vacant": consumed, "reservations": moved, "motors": (first[0], second[0])}
        return proposal
