"""Filter unusable first-batch clearance before the native coarse stage."""

import json

from evaluate_integrated_row_and_traverse import IntegratedRowAndTraverse
from evaluate_two5_first_descent_clearance import FirstDescentClearance
from evaluate_two5_usable_cached_gap import usable_cached_gap


NATIVE_COARSE_THRESHOLD_M = 0.003


class IntegratedLocalGap(IntegratedRowAndTraverse):
    def reset(self, context):
        super().reset(context)
        actor = getattr(self.active, "controller", None)
        if not isinstance(actor, FirstDescentClearance):
            return

        control = actor.controller
        native_capture = control._capture_alignment
        reported = False

        def capture_before_coarse(observation, local):
            nonlocal reported
            broad_error = local.get("broad_error_m")
            if (
                control.batch_index != 0 or control.stage != "LOCAL_ALIGN"
                or broad_error is None or abs(broad_error) >= NATIVE_COARSE_THRESHOLD_M
                or "xy_coarse_measurement" in (control.current_report or {})
            ):
                return native_capture(observation, local)

            usable = usable_cached_gap({"local_align": local})["local_align"]
            if usable is not local and not reported:
                print(json.dumps({"event": "local_gap_rejected_before_coarse",
                                  "step": control.total_steps, "gap_m": local.get("gap_width_m"),
                                  "broad_error_m": broad_error}), flush=True)
                reported = True
            return native_capture(observation, usable)

        control._capture_alignment = capture_before_coarse
