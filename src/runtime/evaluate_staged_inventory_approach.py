"""Clear the source cookies before descending to the first selected window."""

import numpy as np

from evaluate_integrated_with_source_windows import IntegratedWithSourceWindows
from evaluate_research_hybrid_source_windows import SourceWindowTransfer


class StagedApproachWindowTransfer(SourceWindowTransfer):
    def start_transfer(self):
        super().start_transfer()
        control = self.transfer.controller
        native_servo = control._servo
        high_waypoint = None
        finished_staging = False

        def approach_from_above(observation, target, rotation, speed=0.004, tolerance=0.0025):
            nonlocal high_waypoint, finished_staging
            if control.stage != "APPROACH" or control.batch_index != 0 or finished_staging:
                return native_servo(observation, target, rotation, speed, tolerance)

            wrist, _ = control._snapshot_pose(observation)
            if high_waypoint is None:
                if wrist[2] - target[2] < 0.065 or np.linalg.norm(wrist[:2] - target[:2]) < 0.04:
                    finished_staging = True
                    return native_servo(observation, target, rotation, speed, tolerance)
                high_waypoint = np.array([target[0], target[1], target[2] + 0.050])
                print(f"Source window high waypoint: {high_waypoint.tolist()}", flush=True)

            action, reached = native_servo(observation, high_waypoint, rotation, 0.008, tolerance)
            if reached:
                finished_staging = True
                control._metric = None
                control._last_progress = control.total_steps
                print("Source window high waypoint reached", flush=True)
            return action, False

        control._servo = approach_from_above


class IntegratedStagedInventoryApproach(IntegratedWithSourceWindows):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = StagedApproachWindowTransfer(output=None, active_view=True)
        self.active.reset(self.context)
