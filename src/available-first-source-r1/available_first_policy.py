"""Choose a visibly available outer source when neither interior source has a packet."""

import json

from outer_final_policy import make_candidate as make_outer_final_candidate
from unified_visual_capacity_policy import UnifiedVisualCapacityPolicy

ORIGINAL_CHOOSE_SOURCE = UnifiedVisualCapacityPolicy.choose_source_column


def choose_supported_column(original_column, readings):
    supported = [row for row in readings if row['state'] == 'present'
                 and row['confidence'] >= .65 and row['count_interval'] == [5, 5]
                 and len(row['indices']) == 5]
    if any(row['column'] in (2, 3) for row in supported):
        return original_column
    scores = {column: sum(5 for row in supported if row['column'] == column)
              for column in (1, 4)}
    best = max(scores, key=scores.get)
    return best if scores[best] else original_column


def choose_source(self, observation):
    original, readings = ORIGINAL_CHOOSE_SOURCE(self, observation)
    selected = choose_supported_column(original, readings)
    if selected != original:
        print(json.dumps({'event': 'select_available_outer_source', 'original_column': original,
                          'selected_column': selected,
                          'reason': 'no interior five-cookie packet supported by initial public RGB'}), flush=True)
    return selected, readings


def make_candidate():
    UnifiedVisualCapacityPolicy.choose_source_column = choose_source
    return make_outer_final_candidate()
