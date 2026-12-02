"""Keep the loaded wrist steady until a short batch reaches target clearance."""

import json

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two10_carry_slip_recheck import CarrySlipRecheck


class ShortLoadTurnAtTarget(CarrySlipRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.transit_rotation = None
        self.transit_batch = None
        self.turn_started = False

    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        controller = self.controller
        if (
            self.pending is not None or controller.stage != "TRANSPORT"
            or not 1 <= controller.count <= 3
        ):
            return super().pause_transport(observation, target, rotation, *args, **kwargs)
        wrist, current_rotation = controller._snapshot_pose(observation)
        if self.transit_batch != controller.batch_index:
            self.transit_batch = controller.batch_index
            self.transit_rotation = current_rotation
            self.turn_started = False
            self.log("short_load_transit_attitude", count=controller.count)
        target = np.asarray(target, dtype=float)
        horizontal = float(np.linalg.norm(wrist[:2] - target[:2]))
        height_error = abs(float(wrist[2] - target[2]))
        if not self.turn_started and horizontal <= 0.028 and height_error <= 0.012:
            self.turn_started = True
            self.log("short_load_turn_above_target", horizontal_mm=1000 * horizontal,
                     height_error_mm=1000 * height_error)
        if self.turn_started:
            return super().pause_transport(observation, target, rotation, *args, **kwargs)

        # Translating with the cached pose cannot authorize the placement transition.
        action, _ = super().pause_transport(observation, target, self.transit_rotation, *args, **kwargs)
        return action, False


if __name__ == "__main__":
    evaluation.CrossColumnVisual = ShortLoadTurnAtTarget
    evaluation.main()
