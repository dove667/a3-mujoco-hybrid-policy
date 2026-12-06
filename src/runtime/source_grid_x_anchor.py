"""Replace the legacy source-anchor X estimate using the existing RGB grid."""
import numpy as np
from source_x_bound import grid_group_xy


class SourceGridXAnchor:
    def __init__(self, anchor, endpoints, probability, emit):
        self.anchor = anchor
        self.endpoints = np.asarray(endpoints, dtype=float).copy()
        self.probability = np.asarray(probability, dtype=float).copy()
        if self.endpoints.shape != (4,) or self.probability.shape != (80,):
            raise ValueError("Require four RGB grid endpoints and 80 occupancy probabilities")
        if not np.isfinite(self.endpoints).all() or not np.isfinite(self.probability).all():
            raise ValueError("Require finite public predictions")
        self.emit = emit
        self.original = anchor.group_xy
        self.seen = set()
        self.installed = self.group_xy
        anchor.group_xy = self.installed

    def group_xy(self, column, start, count):
        original = self.original(column, start, count)
        if not (1 <= column <= 4 and 0 <= start < 20 and 1 <= count <= 20-start):
            return original
        indices = list(range((column-1)*20+start, (column-1)*20+start+count))
        if np.min(self.probability[indices]) < .95:
            return original
        predicted = grid_group_xy(self.endpoints, column, start, count, .0088333333333333)
        result = np.asarray(original, dtype=float).copy()
        result[0] = predicted[0]
        key = (column, start, count)
        if key not in self.seen:
            self.seen.add(key)
            self.emit({"event": "source_grid_replaces_legacy_anchor_x",
                       "column": int(column), "start": int(start), "count": int(count),
                       "original_xy": np.asarray(original).tolist(),
                       "replaced_x": float(result[0]),
                       "minimum_probability": float(np.min(self.probability[indices])),
                       "retained_x_bound_m": .008})
        return result

    def restore(self):
        if self.anchor.group_xy is self.installed:
            self.anchor.group_xy = self.original
