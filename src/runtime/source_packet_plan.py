"""Install initial RGB source packets while preserving the controller's target plan."""

import numpy as np


def requires_source_replan(control, probability):
    values = np.asarray(probability)
    if values.shape != (80,) or not np.isfinite(values).all():
        raise ValueError('Require eighty finite source probabilities')
    if control.batch_index != 0 or control.total_steps != 0:
        return False
    return any(np.any(values[row['planned_indices']] < .1) for row in control.batch_ledger)


def install_source_packets(control, groups, emit):
    if (control.batch_index != 0 or control.total_steps != 0
            or list(control.batch_sizes) != [5] * len(groups)):
        return False
    copied = []
    used = set()
    for group in groups:
        column, start = group['column'], group['start']
        indices = list(group['indices'])
        expected = list(range((column-1)*20+start, (column-1)*20+start+5))
        if (column not in range(1,5) or start not in range(16) or indices != expected
                or used.intersection(indices)):
            raise ValueError('Require complete nonoverlapping five-position source windows')
        used.update(indices)
        copied.append({**group, 'indices': indices})
    original_request = control.perception_request
    original_groups = [list(row['planned_indices']) for row in control.batch_ledger]
    for entry, group in zip(control.batch_ledger, copied, strict=True):
        entry['planned_indices'] = list(group['indices'])
    logged = set()

    def request():
        batch = control.batch_index
        if 0 <= batch < len(copied):
            control.source_column = copied[batch]['column']
        result = original_request()
        if 0 <= batch < len(copied):
            group = copied[batch]
            # An older final-source wrapper may have changed the column again.
            control.source_column = group['column']
            result.update(source_column=group['column'], source_start_index=group['start'],
                          planned_indices=list(group['indices']), requested_indices=list(group['indices']))
            if batch not in logged:
                emit({'event':'initial_rgb_source_packet_request', 'batch':batch,
                      'column':group['column'], 'start':group['start'], 'indices':group['indices'],
                      'confidence':group['confidence']})
                logged.add(batch)
        return result

    control.perception_request = request
    emit({'event':'install_initial_rgb_source_packets', 'original_groups':original_groups,
          'selected_groups':copied, 'scope':'initial source selection only; native grasp verification retained'})
    return True
