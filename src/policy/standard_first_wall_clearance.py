"""Review the first fixed-packet large-box descent against the public rim."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from integrated_final_source_recovery import IntegratedFinalSourceRecovery
from multitarget_policy import configured
from public_controller_readout import policy_controller


class StandardFirstWallClearance(IntegratedFinalSourceRecovery):
    def act(self, observation, task=""):
        control = policy_controller(self)
        if (control is not None and getattr(control, "is_2x10", False)
                and getattr(control, "explicit_packet_adapter", None) is None):
            if self.native_large_wall_servo is not None and (
                control is not self.wall_control or control.stage != "PLACE" or control.batch_index != 0
            ):
                self.restore_large_wall_servo()
            if (not self.variable_branch and not self.missing_source_column
                    and list(control.batch_sizes) == [5, 5, 5, 5]
                    and control.stage == "PLACE" and control.batch_index == 0
                    and self.wall_batch is None and not control._repairing
                    and control._placement_goal is not None):
                self.review_standard_first_placement(control, observation)
        return super().act(observation, task)

    def review_standard_first_placement(self, control, observation):
        self.wall_batch = control.batch_index
        scene = next((row["refined"] for row in self.events
                      if row.get("event") == "initial_public_target_scene"), None)
        if scene is None or scene["instance_count"] != 1:
            return
        occupancy = scene["instances"][0]["occupied_slot_probabilities"]
        if len(occupancy) != 20 or any(value >= .05 for value in occupancy):
            return
        center = np.asarray(control._expected_local_center, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all() or center[0] >= -.015:
            return
        self.review_projected_wall_clearance(
            control, observation, float(-center[0]), "review_standard_large_first_packet_wall",
        )


def make_candidate():
    install_base_geometry_hook()
    return configured(StandardFirstWallClearance)
