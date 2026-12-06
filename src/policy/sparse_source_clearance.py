"""Lift the empty hand above reserved stock before a long cross-column approach."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from sparse_near_posture_trial import SparseNearPostureTrial


SOURCE_PITCH_M = .0088333333333333
MIN_APPROACH_M = .10
STOCK_RADIUS_M = .045
HEIGHT_ABOVE_APPROACH_M = .09


def crossed_stock(start, target, positions):
    """Check whether stock lies near the interior of the horizontal traverse."""
    direction = target[:2] - start[:2]
    distance = np.linalg.norm(direction)
    if distance < MIN_APPROACH_M or len(positions) == 0:
        return False
    positions = np.asarray(positions)
    along = (positions - start[:2]) @ direction / distance**2
    normal = positions - start[:2] - along[:, None] * direction
    return bool(np.any((along > .10) & (along < .95)
                       & (np.linalg.norm(normal, axis=1) < STOCK_RADIUS_M)))


class SparseSourceClearance(SparseNearPostureTrial):
    """Protect future source batches during the empty-hand return."""

    sparse_source_clearance_hook = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if self.posture_hooks is None or geometry is None:
            return
        grid = next((r["endpoints"] for r in self.events
                     if r.get("event") == "declare_public_retained_source_grid"), None)
        if grid is not None and np.asarray(grid).shape == (4,) and np.isfinite(grid).all():
            self.install_sparse_source_clearance(geometry.control, np.asarray(grid))

    def install_sparse_source_clearance(self, control, grid):
        native = control._servo
        checked = set()
        waypoints = []
        active_batch = None

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal active_batch
            batch = control.batch_index
            pads = np.asarray(observation["observation.force"])[12:14]
            approaching = control.stage == "APPROACH" and np.allclose(target, control._high, atol=1e-7, rtol=0.)
            empty = pads.shape == (2,) and np.isfinite(pads).all() and max(pads) < .12
            if not approaching or not empty or batch != active_batch:
                waypoints.clear()
                active_batch = None
            if approaching and empty and batch > 0 and batch not in checked:
                checked.add(batch)
                route = self.clearance_route(control, observation, np.asarray(target), rotation, grid)
                if route is not None:
                    waypoints.extend(route)
                    active_batch = batch
                    self.emit_neural({
                        "event": "raise_empty_cross_column_source_approach", "batch": batch,
                        "safe_height_m": float(waypoints[0][0][2]),
                        "native_approach_height_m": float(target[2]),
                    })
            if waypoints:
                waypoint, orientation = waypoints[0]
                action, reached = native(observation, waypoint, orientation, min(speed, .012), tolerance)
                if reached:
                    waypoints.pop(0)
                    control._waypoint_reached()
                return action, False
            return native(observation, target, rotation, speed, tolerance)

        control._servo = servo
        self.sparse_source_clearance_hook = control, native, servo

    @staticmethod
    def clearance_route(control, observation, target, rotation, grid):
        batch = control.batch_index
        if (getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(key) for key in
                       ("held_indices", "taken_indices", "extracted_candidate_indices"))
                or (control.current_report or {}).get("attempt") != 1):
            return None
        previous = next((r for r in reversed(control.batch_reports) if r.get("batch_index") == batch - 1), {})
        if previous.get("release_state") != "valid" or not bool(previous.get("bilateral_contact_cleared")):
            return None
        operations = control.explicit_packet_adapter.operations
        current_column = operations[batch]["source"]["indices"][0] // 20
        unpicked = [index for op in operations[batch + 1:] for index in op["source"]["indices"]
                    if index // 20 != current_column]
        stock = [grid_group_xy(grid, index // 20 + 1, index % 20, 1, SOURCE_PITCH_M) for index in unpicked]
        position, current_rotation = control._snapshot_pose(observation)
        if not np.isfinite(np.r_[position, target]).all() or not crossed_stock(position, target, stock):
            return None
        height = max(float(position[2]), float(target[2]) + HEIGHT_ABOVE_APPROACH_M)
        return [(np.r_[position[:2], height], current_rotation), (np.r_[target[:2], height], rotation)]

    def restore_sparse_source_clearance(self):
        if self.sparse_source_clearance_hook is not None:
            control, native, wrapper = self.sparse_source_clearance_hook
            if control._servo is not wrapper:
                raise RuntimeError("Unexpected source-clearance servo replacement")
            control._servo = native
            self.sparse_source_clearance_hook = None

    def reset(self, context):
        self.restore_sparse_source_clearance()
        super().reset(context)

    def close(self):
        self.restore_sparse_source_clearance()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseSourceClearance)
