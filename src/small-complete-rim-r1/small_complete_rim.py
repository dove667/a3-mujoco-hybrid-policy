"""Track supported small-box rims without reclassifying capacity after filling."""
import copy

import numpy as np
from boundary_axis_refinement import refine_target_regions
from public_rim_template import PublicRimTemplate, measurement


class SmallEmptyRimTemplate(PublicRimTemplate):
    """Extend the existing pose tracker to a confidently empty inferred cap10 box."""

    def __init__(self, initial, *, refine=refine_target_regions):
        instances = initial.get("instances", [])
        target = instances[0] if len(instances) == 1 else {}
        occupancy = np.asarray(target.get("occupied_slot_probabilities"), dtype=float)
        quality = np.asarray([
            initial.get("count_probability", np.nan),
            target.get("desired_count_probability", np.nan),
            initial.get("plane_z_m", np.nan),
        ])
        # The frozen scene head outputs twenty slot probabilities for either capacity.
        if (measurement(initial) is None or not np.isfinite(quality).all()
                or quality[0] < .95 or quality[1] < .95
                or target.get("desired_count_prediction") != 10
                or occupancy.shape != (20,) or not np.isfinite(occupancy).all()
                or np.any((occupancy < 0) | (occupancy > .05))):
            raise ValueError("Require a supported public single empty cap10 template")
        self.scene = copy.deepcopy(initial)
        self.initial_shape = np.asarray([target["short_side_m"], target["long_side_m"]])
        self.refine = refine
        self.last_refined = None
