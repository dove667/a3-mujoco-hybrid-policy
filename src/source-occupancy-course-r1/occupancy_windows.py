"""Choose disjoint complete packets from independently predicted source positions."""

from occupancy_model import confirmed_windows


def select_disjoint_windows(probability, packets, threshold=.95):
    if not isinstance(packets, int) or not 1 <= packets <= 16:
        raise ValueError('Require 1..16 source packets')
    candidates = confirmed_windows(probability, 5, threshold)
    selected = []
    used = set()
    # Public robot geometry favors the two interior columns for initial access.
    for column in (2, 3, 1, 4):
        rows = sorted((row for row in candidates if row['column'] == column),
                      key=lambda row: row['start'])
        for row in rows:
            if not used.intersection(row['indices']):
                selected.append(row)
                used.update(row['indices'])
                if len(selected) == packets:
                    return selected
    return []
