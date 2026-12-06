"""Use two disjoint confirmed windows when only one source column is visible."""

import json

from rank_two_view_source_windows import choose_windows as baseline_choose
from rank_two_view_source_windows import confirmed


def choose_windows(readings, *, use_interior):
    rows = list(readings)
    chosen = baseline_choose(rows, use_interior=use_interior)
    if len(chosen) != 1:
        return chosen
    first = chosen[0]
    used = set(first['indices'])
    candidates = [row for row in rows if confirmed(row)
                  and row['column'] == first['column']
                  and not used.intersection(row['indices'])]
    if not candidates:
        return chosen
    second = min(candidates, key=lambda row: (abs(row['start'] - first['start']), row['start']))
    pair = sorted([first, second], key=lambda row: row['start'])
    print(json.dumps({'event': 'same_column_disjoint_windows',
                      'groups': [{'column': row['column'], 'start': row['start']} for row in pair],
                      'evidence': 'two complete nonoverlapping windows from parent public visual evidence'}), flush=True)
    return pair
