"""Preserve space for both spare-box columns when the wrist rim is partial."""

from collections.abc import Mapping

import numpy as np

from dual_stable_descent import DualStableDescent
from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from small_box_wall_clearance import payload_projection


MAX_LANE_SHIFT_M = .005
MIN_RIM_DISAGREEMENT_M = .0045
MIN_OUTER_WALL_MARGIN_M = .004


class DualSpareMetricClearance(DualStableDescent):
    def ensure_anchor(self):
        super().ensure_anchor()
        if self.multitarget_schedule is None or not self.continuation_installed:
            return
        spare = self.multitarget_schedule["batch_target_indices"][1]
        control = policy_controller(self)
        if (control is None or tuple(getattr(control, "public_target_columns", ())) != COLUMNS
                or getattr(control, "_spare_metric_clearance_installed", False)):
            return

        original = control._place_pose
        logged = False

        def place_pose(scene, clearance=0.0):
            nonlocal logged
            position, rotation = original(scene, clearance)
            if (control.batch_index != 1 or self.routed_target != spare
                    or control.count != 5 or control._repairing):
                return position, rotation
            lane = self.review_spare_lane(control, position, rotation, spare)
            if lane is None:
                return position, rotation
            axis, shift, details = lane
            control._expected_local_center = np.asarray(control._expected_local_center) + [shift, 0., 0.]
            if not logged:
                logged = True
                self.emit_neural({"event": "restore_spare_lane_clearance_from_front_rim", **details})
            return position + shift * axis, rotation

        control._place_pose = place_pose
        control._spare_metric_clearance_installed = True

    def review_spare_lane(self, control, position, rotation, spare):
        report = control.current_report or {}
        if report.get("grasp_verified") is not True or report.get("count_verified") is not True:
            return None
        width = control._held_width
        if width is None or not np.isfinite(width) or width <= 0.:
            return None

        box = control._target_box_reference or {}
        views = box.get("pose_diagnostics") or {}
        wrist = views.get("left_wrist") or {}
        if (box.get("pose_camera") != "left_wrist" or box.get("anchor_confirmed") is not True
                or wrist.get("valid") is not True or wrist.get("metric_observable") is not False):
            return None
        center = np.asarray(box.get("center"), dtype=float)
        yaw = float(box.get("yaw", np.nan))
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(yaw):
            return None
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        front, source = self.spare_front_reference(views.get("front") or {}, spare, axis, yaw)
        if front is None:
            return None
        disagreement = float(axis[:2] @ (front - center[:2]))
        if not np.isfinite(disagreement) or disagreement < MIN_RIM_DISAGREEMENT_M:
            return None

        reference = {"center": [*front, center[2]], "yaw": yaw}
        projection = payload_projection(report, position, rotation, reference, control.half_size, width)
        if projection is None:
            return None
        axis, projected_center, extent = projection
        geometry = control.geometry
        get = geometry.get if isinstance(geometry, Mapping) else lambda key: getattr(geometry, key)
        inner_half = float(get("target_bin_half_size_m")[0] - get("bin_wall_thickness_m"))
        margin = inner_half - projected_center - extent
        shift = min(MAX_LANE_SHIFT_M, disagreement, margin - MIN_OUTER_WALL_MARGIN_M)
        if projected_center <= 0. or not np.isfinite(shift) or shift < .0005:
            return None
        return axis, shift, {
            "batch": control.batch_index,
            "front_geometry": source,
            "front_minus_wrist_m": disagreement,
            "planned_center_x_m": projected_center,
            "extra_outward_shift_m": shift,
            "projected_outer_wall_margin_m": margin - shift,
        }

    def spare_front_reference(self, view, spare, axis, yaw):
        if (
            view.get("valid") and view.get("metric_observable")
            and float(view.get("confidence") or 0.) >= .70
            and float(view.get("visible_rim_fraction") or 0.) >= .90
            and float(view.get("instance_initial_iou") or 0.) >= .55
        ):
            initial = self.multitarget_schedule["targets"][spare]
            center = np.asarray(view.get("center"), dtype=float)
            heading = float(view.get("yaw", np.nan))
            if (
                center.shape == (3,) and np.isfinite(center).all() and np.isfinite(heading)
                and abs(heading - yaw) <= .08
                and abs(axis[:2] @ (center[:2] - np.asarray(initial["center_xy_m"]))) <= .004
            ):
                return center[:2], "current metric front rim corroborated by initial box"
        if view.get("valid") is not False or spare != self.spare_lane_target:
            return None, None
        rim = next((row for row in reversed(self.events)
                    if row.get("event") == "review_dual_spare_rim_for_lane_clearance"
                    and row.get("target_instance") == spare and row.get("accepted")), None)
        if rim is not None:
            center = np.asarray(rim["center_xy_m"], dtype=float)
            if center.shape == (2,) and np.isfinite(center).all():
                return center, "registered front rim"
        return None, None


def make_candidate():
    install_base_geometry_hook()
    return configured(DualSpareMetricClearance)
