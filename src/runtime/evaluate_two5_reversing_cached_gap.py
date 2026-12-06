"""Request fresh alignment after incompatible corrections from unusable cached gaps."""

import json

from evaluate_integrated_local_gap import NATIVE_COARSE_THRESHOLD_M
from evaluate_joint_transfer import IntegratedJointTransfer
from evaluate_two5_first_descent_clearance import FirstDescentClearance


class ReversingCachedGap:
    def __init__(self, control):
        self.control = control
        self.native_alignment = control._alignment_now
        self.previous_error = None
        self.refresh_requested = False
        control._alignment_now = self.align

    def align(self, observation, scene):
        control = self.control
        alignment = self.native_alignment(observation, scene)
        gap = alignment.get("gap_width_m")
        if (
            control.stage != "LOCAL_ALIGN" or control.batch_index != 0
            or alignment.get("measurement_source") != "retained_world_gap_geometry"
            or gap is None or float(gap) > 0
        ):
            return alignment

        error = float(alignment.get("broad_error_m") or 0.0)
        if abs(error) >= NATIVE_COARSE_THRESHOLD_M:
            if not self.refresh_requested and self.previous_error is not None and error * self.previous_error < 0:
                self.refresh_requested = True
                print(json.dumps({
                    "event": "reversing_cached_gap_reobserve", "step": control.total_steps,
                    "gap_mm": 1000 * gap, "previous_error_mm": 1000 * self.previous_error,
                    "current_error_mm": 1000 * error,
                }), flush=True)
            self.previous_error = error
        if self.refresh_requested:
            control._alignment_geometry = None
            return {}
        return alignment


class IntegratedReversingCachedGap(IntegratedJointTransfer):
    def reset(self, context):
        super().reset(context)
        actor = getattr(self.active, "controller", None)
        if isinstance(actor, FirstDescentClearance):
            ReversingCachedGap(actor.controller)
