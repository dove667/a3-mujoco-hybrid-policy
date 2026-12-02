"""Keep target-occupancy ledger continuity when a placement is visually unverified.

r4 fresh-seed evidence (1189967979): all six batches released validly with
count_verified=True, but placement_audit returned unknown/invalid once the box
already held cookies and the multi-view RGB fit became occluded. rule_controller
then calls _commit(placement, False), which leaves taken/placed/completed_indices
and target_local_bounds empty. _place_pose reads the previous batch's
target_local_bounds to offset the next packet; without it later packets stack on
the occupied region and are rejected by the placement audit.

This diagnostic only fills the occupancy ledger from public evidence (release
state, gripper opening/contact, verified grasp count, nominal CAD geometry and
the controller's own expected local center). It does NOT change the verification
outcome: the batch stays placed_unverified, so no false pass is created.
"""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r3 import FrozenIntegratedTransportDiagnostic
from multitarget_policy import configured
from public_controller_readout import policy_controller


MIN_BOUNDS_HALF_WIDTH_M = 0.010
BOUNDS_Y_MARGIN_M = 0.002


def public_bounds(center, count, half_y):
    """Conservative occupancy bounds from the nominal grid and planned count."""
    c = np.asarray(center, dtype=float)
    if c.shape != (3,) or not np.all(np.isfinite(c)) or count <= 0 or half_y <= 0:
        return None
    span = float(count) * float(half_y) + BOUNDS_Y_MARGIN_M
    return np.array([
        [c[0] - MIN_BOUNDS_HALF_WIDTH_M, c[0] + MIN_BOUNDS_HALF_WIDTH_M],
        [c[1] - span, c[1] + span],
        [c[2] - float(half_y), c[2] + float(half_y)],
    ], dtype=float)


def admissible(control, report):
    release, opened, free = control._release_state(control._obs, control._scene)
    return bool(
        release == "valid" and opened and free
        and report.get("count_verified") is True
        and list((control.ledger or {}).get("planned_indices") or [])
    )


def ledger_patch(control, placement, verified, original, emit):
    if verified:
        return original(placement, True)
    entry = control.ledger
    report = dict(control.current_report or {})
    indices = list(entry.get("planned_indices") or [])
    center = getattr(control, "_expected_local_center", None)
    count = int(getattr(control, "count", 0) or 0)
    half_y = float(np.asarray(getattr(control, "half_size", [0, 0.01, 0]), dtype=float)[1])
    ok = admissible(control, report) and count > 0 and center is not None
    result = original(placement, False)
    if not ok or placement is None:
        return result
    supplied = placement.get("target_local_bounds")
    if supplied is not None and np.asarray(supplied).shape == (3, 2):
        bounds = np.asarray(supplied, dtype=float)
    else:
        bounds = public_bounds(center, count, half_y)
    if bounds is None:
        return result
    entry["target_local_bounds"] = bounds.tolist()
    for index in indices:
        if index not in control.completed_indices:
            control.completed_indices.append(index)
    emit({
        "event": "public_placement_ledger_continuity",
        "batch_index": int(control.batch_index) - 1,
        "planned_indices": indices,
        "count": count,
        "bounds_source": "visual" if supplied is not None else "nominal_grid",
        "target_local_bounds": bounds.tolist(),
        "completed_indices": list(control.completed_indices),
    })
    return result


class PlacementLedgerContinuityDiagnostic(FrozenIntegratedTransportDiagnostic):
    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        if control is None or getattr(control, "_ledger_continuity_installed", False):
            return
        original = control._commit
        emit = self.emit_neural

        def commit(placement, verified=True):
            return ledger_patch(control, placement, verified, original, emit)

        control._commit = commit
        control._ledger_continuity_installed = True


def make_candidate():
    install_base_geometry_hook()
    return configured(PlacementLedgerContinuityDiagnostic)
