"""Adjust dual-box insertion clearance using the public route and nominal CAD."""

from collections.abc import Mapping

import numpy as np

from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller


INSET_M = 0.002
SECOND_COLUMN_SHIFT_M = 0.002
MIN_WALL_MARGIN_M = 0.0015


def second_column_outward_shift(control, center_x):
    """Preserve nominal wall clearance when separating adjacent loaded columns."""
    report = control.current_report or {}
    if report.get("count_verified") is not True:
        return 0.
    if not any(
        row["batch_index"] == 0 and row.get("outcome") in {"placed", "placed_unverified"}
        for row in control.batch_reports
    ):
        return 0.

    geometry = control.geometry
    get = geometry.get if isinstance(geometry, Mapping) else lambda key: getattr(geometry, key, None)
    half_size = get("target_bin_half_size_m")
    wall = get("bin_wall_thickness_m")
    if half_size is None or wall is None:
        return 0.
    inner = float(half_size[0]) - float(wall)
    packet_half_width = float(control.half_size[0])
    if not np.isfinite([inner, packet_half_width]).all() or packet_half_width <= 0:
        return 0.
    limit = inner - abs(center_x) - packet_half_width - MIN_WALL_MARGIN_M
    return float(np.copysign(max(0., min(SECOND_COLUMN_SHIFT_M, limit)), center_x))


class DualFirstClearanceTrial(PlacementLedgerContinuityDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.continuation_installed:
            return
        control = policy_controller(self)
        if control is None or getattr(control, "_dual_first_clearance_installed", False):
            return
        if tuple(getattr(control, "public_target_columns", ())) != COLUMNS:
            return

        original = control._place_pose
        recorded_batches = set()

        def place_pose(scene, clearance=0.0):
            position, rotation = original(scene, clearance)
            batch = control.batch_index
            if batch not in (0, 1, 2) or control.count != 5 or control._repairing:
                return position, rotation

            box = control._target_box_reference
            center = np.asarray(control._expected_local_center, dtype=float)
            if box is None or center.shape != (3,) or not np.isfinite(center).all():
                return position, rotation
            yaw = float(box["yaw"])
            if not np.isfinite(yaw) or abs(center[0]) < INSET_M:
                return position, rotation

            if batch == 2:
                if 0 not in recorded_batches or self.routed_target != 0:
                    return position, rotation
                shift = second_column_outward_shift(control, center[0])
                if abs(shift) < 0.0001:
                    return position, rotation
                event_name = "offset_dual_second_column_away_from_first"
                shift_field = "outward_local_x_m"
            else:
                shift = -np.copysign(INSET_M, center[0])
                event_name = "inset_public_dual_first_placement"
                shift_field = "inset_local_x_m"

            control._expected_local_center = center + [shift, 0.0, 0.0]
            world_shift = shift * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            if batch not in recorded_batches:
                recorded_batches.add(batch)
                self.emit_neural({
                    "event": event_name,
                    "batch": batch,
                    "target_instance": self.routed_target,
                    "center_x_before_m": float(center[0]),
                    shift_field: float(shift),
                })
            return position + world_shift, rotation

        control._place_pose = place_pose
        control._dual_first_clearance_installed = True


def make_candidate():
    install_base_geometry_hook()
    return configured(DualFirstClearanceTrial)
