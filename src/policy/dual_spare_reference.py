"""Bound a final spare-box placement when the current target estimate regresses."""

from collections.abc import Mapping
import math

import numpy as np

from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from small_box_wall_clearance import payload_projection
from sparse_first_lane_order import SparseFirstLaneOrder


MAX_SHIFT_M = .0015
MIN_WALL_MARGIN_M = .001
INITIAL_REFERENCE = "initial public RGB instance geometry"


def bounded_outward_shift(correction, prior_error, lane_x, radius, inner_half):
    values = (correction, prior_error, lane_x, radius, inner_half)
    if not all(map(math.isfinite, values)) or min(prior_error, radius, inner_half) <= 0.:
        return 0.
    if correction * lane_x <= 0. or abs(correction) <= prior_error:
        return 0.
    available = inner_half - abs(lane_x) - radius - MIN_WALL_MARGIN_M
    return math.copysign(max(0., min(abs(correction), available, MAX_SHIFT_M)), correction)


class DualSpareReference(SparseFirstLaneOrder):
    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.continuation_installed:
            return
        control = policy_controller(self)
        if (control is None or tuple(getattr(control, "public_target_columns", ())) != COLUMNS
                or getattr(control, "_dual_spare_reference_installed", False)):
            return
        original = control._place_pose
        logged = False

        def place_pose(scene, clearance=0.):
            nonlocal logged
            position, rotation = original(scene, clearance)
            if control.batch_index != 3 or control.count != 5 or control._repairing:
                return position, rotation
            adjustment = self.spare_adjustment(control, position, rotation)
            if adjustment is None:
                return position, rotation
            axis, correction, shift, margin = adjustment
            control._expected_local_center = np.asarray(control._expected_local_center) + [shift, 0., 0.]
            if not logged:
                logged = True
                self.emit_neural({
                    "event": "bound_dual_spare_lateral_reference",
                    "batch": control.batch_index,
                    "prior_minus_fallback_m": correction,
                    "outward_shift_m": shift,
                    "nominal_wall_margin_after_m": margin,
                })
            return position + shift * axis, rotation

        control._place_pose = place_pose
        control._dual_spare_reference_installed = True

    @staticmethod
    def spare_adjustment(control, position, rotation):
        report = control.current_report or {}
        if report.get("grasp_verified") is not True or report.get("count_verified") is not True:
            return None
        current = control._target_box_reference or {}
        if current.get("position_source") != INITIAL_REFERENCE or current.get("occluded"):
            return None
        previous = next((row for row in reversed(control.batch_reports)
                         if row.get("batch_index") == 1 and row.get("release_state") == "valid"
                         and row.get("count_verified") is True), None)
        if previous is None:
            return None
        reference = previous.get("target_box_reference") or {}
        if (reference.get("position_source") == INITIAL_REFERENCE
                or reference.get("anchor_confirmed") is not True or reference.get("occluded")
                or float(reference.get("confidence") or 0.) < .65):
            return None
        prior_error = float(reference.get("position_error_m") or 0.)
        if not 0. < prior_error < float(current.get("position_error_m") or 0.):
            return None
        width = control._held_width
        if width is None or not math.isfinite(width) or width <= 0.:
            return None
        projection = payload_projection(report, position, rotation, current, control.half_size, width)
        if projection is None:
            return None
        axis, lane_x, radius = projection
        previous_center = np.asarray(reference.get("center"), dtype=float)
        if previous_center.shape != (3,) or not np.isfinite(previous_center).all():
            return None
        correction = float(axis @ (previous_center - np.asarray(current["center"])))
        geometry = control.geometry
        if isinstance(geometry, Mapping):
            inner_half = float(geometry["target_bin_half_size_m"][0] - geometry["bin_wall_thickness_m"])
        else:
            inner_half = float(geometry.target_bin_half_size_m[0] - geometry.bin_wall_thickness_m)
        shift = bounded_outward_shift(correction, prior_error, lane_x, radius, inner_half)
        if not shift:
            return None
        return axis, correction, shift, inner_half - abs(lane_x + shift) - radius


def make_candidate():
    install_base_geometry_hook()
    return configured(DualSpareReference)
