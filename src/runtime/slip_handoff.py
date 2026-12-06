"""Share displacement evidence across sensing modes using matched public views."""

import numpy as np


class SlipHandoff:
    def __init__(self, maximum_age_steps=8):
        self.maximum_age_steps = maximum_age_steps
        self.key = None
        self.pair = None

    def clear(self):
        self.key = None
        self.pair = None

    def apply(self, raw, proposed, *, key, step, count, neural, neural_anchor):
        if key != self.key:
            self.clear()
            self.key = key
        if raw.get("count") is not None and raw["count"] != count:
            self.clear()
            return proposed, None
        raw_center = raw.get("center_tool")
        if (raw_center is None or raw.get("count") != count
                or float(raw.get("count_confidence") or 0) < .65
                or float(raw.get("pose_confidence") or 0) < .6):
            return proposed, None
        raw_center = np.asarray(raw_center, dtype=float)
        if raw_center.shape != (3,) or not np.isfinite(raw_center).all():
            return proposed, None
        if neural:
            center = np.asarray(proposed["center_tool"], dtype=float)
            anchor = np.asarray(neural_anchor, dtype=float)
            self.pair = (raw_center.copy(), center - anchor, step)
            slip = float(proposed["slip_m"])
            mode = "neural"
        elif self.pair is not None and 0 <= step - self.pair[2] <= self.maximum_age_steps:
            raw_anchor, displacement, _ = self.pair
            slip = float(np.linalg.norm(displacement + raw_center - raw_anchor))
            mode = "matched_raw"
        else:
            return proposed, None
        generation = f"public_grasp_slip:{key}"
        held = {**proposed, "slip_m": slip, "geometry_generation": generation,
            "slip_basis": mode}
        if raw.get("measurement_id") is not None:
            held["measurement_id"] = raw["measurement_id"]
        event = {"event": "public_slip_handoff", "step": step, "mode": mode,
            "raw_slip_m": raw.get("slip_m"), "selected_slip_m": slip,
            "measurement_id": held.get("measurement_id"), "generation": generation,
            "calibration_age_steps": step - self.pair[2]}
        return held, event
