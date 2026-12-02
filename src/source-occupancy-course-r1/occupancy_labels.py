"""Offline reset labels for source presence; never imported by actor code."""

import numpy as np


def offline_source_mask(metadata):
    scenario = metadata.get('scenario')
    if not scenario:
        return np.ones(80, dtype=np.float32)
    active = scenario['active_cookie_ids']
    removed = scenario['removed_cookie_ids']
    if (len(set(active)) != len(active) or len(set(removed)) != len(removed)
            or set(active) & set(removed) or set(active) | set(removed) != set(range(80))
            or len(active) != scenario['initial_source_count']):
        raise ValueError('Require an exact 80-position initial source partition')
    mask = np.zeros(80, dtype=np.float32)
    mask[active] = 1
    return mask
