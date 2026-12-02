"""Stop descending when a long load is supported and finger forces rise together."""

import sys

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two10_precenter_rear_grasp import PrecenterRearGrasp


class SupportedRelease(PrecenterRearGrasp):
    def __init__(self, context):
        super().__init__(context)
        self.placement = None
        self.force_frames = 0
        self.start_opening = None
        self.early_release = False

    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        if self.early_release and self.controller.stage == "OPEN":
            return self.controller._hold(), False
        return super().pause_transport(observation, target, rotation, *args, **kwargs)

    def act(self, observation, task=""):
        controller = self.controller
        target = controller._placement_goal
        if controller.stage != "PLACE" or controller.count < 7 or target is None:
            if controller.stage != "OPEN":
                self.force_frames = 0
                self.placement = None
                self.early_release = False
            return super().act(observation, task)

        if self.placement is not target:
            self.placement = target
            self.start_opening = float(observation["observation.state"][7])
            self.force_frames = 0
        wrist, rotation = controller._snapshot_pose(observation)
        gap = np.asarray(target[0]) - wrist
        pads = controller._touch(observation)
        opening = float(observation["observation.state"][7])
        supported = (
            np.linalg.norm(gap[:2]) <= 0.008 and abs(gap[2]) <= 0.009
            and min(pads) >= 3.0 and max(pads) >= 5.0
            and opening - self.start_opening >= 0.008
        )
        self.force_frames = self.force_frames + 1 if supported else 0
        if self.force_frames >= 2:
            controller._put_position = wrist.copy()
            controller._put_rotation = rotation.copy()
            controller._release_goal = 1.0
            controller.opening = 1.0
            controller._stable = 0
            controller.ledger["state"] = "placed_pending_release"
            self.early_release = True
            self.log("release_at_support", pads_n=pads.tolist(), remaining_z_mm=float(-1000 * gap[2]),
                     horizontal_mm=float(1000 * np.linalg.norm(gap[:2])))
            controller._advance("OPEN")
        return super().act(observation, task)


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {"baseline": PrecenterRearGrasp, "candidate": SupportedRelease}[variant]
    evaluation.main()
