"""Restart an empty, obstructed late grasp with a vertical retreat."""

import numpy as np
from evaluate_two10_anchored_descent import AnchoredDescent
from evaluate_two10_late_small_load_descent import LateSmallLoadDescent, LateSmallLoadDescentHybrid


class EarlyContactRetreat(LateSmallLoadDescent):
    def __init__(self, context):
        super().__init__(context)
        self.act_before_contact_retreat = self.controller.act
        self.controller.act = self.act_with_contact_retreat
        self.retreating = False
        self.retreated_batches = set()
        self.previous_max_force = 0.0

    def act_with_contact_retreat(self, observation, scene):
        controller = self.controller
        pads = controller._touch(observation)
        force = float(max(pads))
        if self.retreating:
            if force > 18:
                controller._finish_unknown("excess force during empty vertical source retreat")
                return controller._hold()
            action = self.act_before_contact_retreat(observation, scene)
            if controller.stage != "RECOVER_PATH":
                self.retreating = False
            return action

        onset = self.previous_max_force < 3 and 6.5 <= force <= 12 and min(pads) < 0.25
        self.previous_max_force = force
        if (
            not onset or controller.stage != "DESCEND" or controller._repairing
            or controller.batch_index == 0 or controller.batch_index in self.retreated_batches
            or not controller._source_path or controller.remaining_steps < 120
        ):
            return self.act_before_contact_retreat(observation, scene)

        position, rotation = controller._snapshot_pose(observation)
        controller._obs = observation
        controller.actual_opening = float(observation["observation.state"][7])
        controller._start_source_recovery("one-sided force rose during empty source descent")
        controller._recovery_waypoints = [(position + np.array([0.0, 0.0, 0.04]), rotation)]
        self.retreating = True
        self.retreated_batches.add(controller.batch_index)
        self.log("early_source_contact_retreat_started", pads_n=pads.tolist(), height_m=float(position[2]))
        return self.act_before_contact_retreat(observation, scene)


class EarlyContactRetreatHybrid(LateSmallLoadDescentHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, AnchoredDescent):
            self.active.controller = EarlyContactRetreat(context)
            self.active.policy = self.active.controller
