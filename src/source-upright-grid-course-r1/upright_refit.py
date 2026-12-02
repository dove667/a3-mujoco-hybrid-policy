"""Use an independently learned initial upright signal to select a CAD refit."""

from collections import Counter
import numpy as np
from upright_grid_runtime import window_score

SOURCE_STAGES = {
    "SELECT", "SOURCE_OBSERVE", "APPROACH", "ALIGN_APPROACH", "LOCAL_ALIGN",
    "XY_COARSE", "ALIGN_OBSERVE", "ALIGN_RETURN", "DESCEND",
}


class InitialUprightRefit:
    def __init__(self, probability, emit, cutoff=.999):
        self.probability = np.asarray(probability).copy()
        self.emit = emit
        self.cutoff = cutoff
        self.disabled = set()
        self.applied = Counter()

    def apply(self, raw, make_upright, indices, stage, pad_forces, presence):
        if stage not in SOURCE_STAGES:
            return raw
        score = window_score(self.probability, indices)
        source_score = window_score(presence, indices)
        if score is None or source_score is None:
            return raw
        key = tuple(indices)
        if max(pad_forces) > .4:
            self.disabled.add(key)
        if (key in self.disabled or score < self.cutoff or source_score < .95
                or raw is None or abs(float(raw.get("tilt_deg", 0))) <= 10):
            return raw
        upright = make_upright()
        if (upright is None or upright.get("center") is None
                or float(upright.get("confidence", 0)) < .45):
            return raw
        self.applied[key] += 1
        if self.applied[key] <= 3:
            self.emit({
                "event": "initial_rgb_upright_refit", "indices": list(indices), "stage": stage,
                "initial_upright_score": score, "initial_presence_score": source_score,
                "raw_visual_tilt_deg": float(raw["tilt_deg"]),
                "upright_fit_confidence": float(upright["confidence"]),
            })
        return {**upright,
                "orientation_source": "initial public RGB P(active and tilt<=3deg) plus upright CAD refit",
                "initial_upright_score": score}
