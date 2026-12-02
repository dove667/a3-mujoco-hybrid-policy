"""Track a supported nonempty small-box rim in the nominal public camera frame."""
import copy

import numpy as np
from boundary_axis_refinement import refine_target_regions
from public_rim_template import PublicRimTemplate, measurement


class OccupiedTargetRimTemplate(PublicRimTemplate):
    def __init__(self, initial, *, refine=refine_target_regions):
        target = initial.get("instances", [{}])[0]
        occupied = np.asarray(target.get("occupied_slot_probabilities"), dtype=float)
        quality = np.asarray([initial.get("count_probability", np.nan),
                              target.get("desired_count_probability", np.nan),
                              initial.get("plane_z_m", np.nan)])
        if (measurement(initial) is None or not np.isfinite(quality).all()
                or quality[0] < .95 or quality[1] < .95
                or target.get("desired_count_prediction") != 10
                or occupied.shape != (20,) or not np.isfinite(occupied).all()
                or np.any((occupied < 0) | (occupied > 1))
                or np.any((occupied[:10] > .05) & (occupied[:10] < .95))
                or not 0 < int((occupied[:10] >= .95).sum()) < 10):
            raise ValueError("Require public single confident nonempty cap10 and supported rim")
        self.scene = copy.deepcopy(initial)
        self.initial_shape = np.asarray([target["short_side_m"], target["long_side_m"]])
        self.refine = refine
        self.last_refined = None
