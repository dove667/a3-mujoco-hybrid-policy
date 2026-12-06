"""Let the native placement controller finish at an observed near-seated pose."""

from collections import deque

import numpy as np
from evaluate_two10_combined_carry_recheck import (
    CombinedCarryRecheck,
    CombinedCarryRecheckHybrid,
)


class NearSeatRelease(CombinedCarryRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.placement_grip = deque(maxlen=4)
        self.near_seat_checked = set()
        self.last_aligned_measurement = None

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        controller = self.controller
        if controller.stage != "PLACE" or controller._placement_goal is None or controller._repairing:
            self.placement_grip.clear()
            self.last_aligned_measurement = None
            return scene

        batch = controller.batch_index
        opening = float(observation["observation.state"][7])
        pads = controller._touch(observation)
        self.placement_grip.append((batch, opening, pads))
        held = scene.get("held") or {}
        identity = held.get("measurement_id")
        slip = held.get("slip_m")
        generation = held.get("geometry_generation")
        if (
            not held.get("measurement_current") or identity is None or generation is None
            or held.get("count") != controller.count or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.75 or slip is None
        ):
            return scene
        if 0 <= slip <= 0.002:
            self.last_aligned_measurement = (batch, generation, controller.total_steps)
            return scene

        prior = self.last_aligned_measurement
        if (
            not 0.004 < slip <= 0.008 or controller._slip_exceedances != 1
            or identity == controller._last_slip_measurement or batch in self.near_seat_checked
            or prior is None or prior[:2] != (batch, generation) or controller.total_steps - prior[2] > 6
            or len(self.placement_grip) != self.placement_grip.maxlen
            or not all(b == batch and 1.0 <= min(force) <= max(force) <= 2.2
                       for b, _, force in self.placement_grip)
            or np.ptp([gap for _, gap, _ in self.placement_grip]) > 0.0015
        ):
            return scene

        box = controller._target_box_reference or {}
        position, rotation = controller._snapshot_pose(observation)
        target, desired_rotation = controller._placement_goal
        error = np.asarray(target) - position
        orientation_error = np.arccos(np.clip((np.trace(rotation.T @ desired_rotation) - 1) / 2, -1, 1))
        if (
            not box.get("anchor_confirmed") or float(box.get("confidence") or 0) < 0.75
            or error[2] > 0 or np.linalg.norm(error) >= 0.0025
            or orientation_error >= 0.035
        ):
            return scene

        # Preserve native approach, release width, contact verification, and retraction.
        self.near_seat_checked.add(batch)
        self.log("near_seat_placement_continues", alarm_mm=1000 * slip,
                 position_error_mm=1000 * np.linalg.norm(error))
        return {**scene, "held": {**held, "slip_m": 0.003}}


class NearSeatReleaseHybrid(CombinedCarryRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, CombinedCarryRecheck):
            self.active.controller = NearSeatRelease(context)
            self.active.policy = self.active.controller
