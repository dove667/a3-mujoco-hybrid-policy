"""Keep a corroborated box pose when an older row estimate exceeds slot tolerance."""

import json

import numpy as np

from evaluate_integrated_side_clearance import IntegratedSideClearance
from evaluate_two5_first_descent_clearance import FirstDescentClearance


def corroborated_box_row(box):
    if float(box.get("visible_rim_fraction") or 0) < 0.85:
        return False
    if box.get("visible") and not box.get("occluded") and float(box.get("confidence") or 0) >= 0.75:
        return True

    # A frozen pose can retain agreement from two unobstructed views of a static box.
    fit = box.get("update_rejected") or {}
    support = box.get("rim_support_by_camera") or {}
    yaw = fit.get("candidate_yaw")
    if (
        float(support.get("front") or 0) < 0.9 or float(support.get("left_wrist") or 0) < 0.7
        or float(fit.get("confidence") or 0) < 0.35 or float(fit.get("rim_fraction") or 0) < 0.9
        or fit.get("at_optimization_boundary") is not False
        or fit.get("movement_m") is None or not 0 <= float(fit["movement_m"]) <= 0.0015
        or yaw is None
    ):
        return False
    yaw_delta = float(yaw) - float(box["yaw"])
    return abs(float(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta)))) <= np.deg2rad(3)


class IntegratedBoundedFirstRow(IntegratedSideClearance):
    def act(self, observation, task=""):
        actor = getattr(self.active, "controller", None)
        if not isinstance(actor, FirstDescentClearance):
            return super().act(observation, task)

        control = actor.controller
        wrapper = self.active
        plan = control._placement_goal
        if (
            control.batch_index != 0 or control.stage != "PLACE" or plan is None
            or plan[0] is wrapper.adjusted_goal or wrapper.initial_y is None
        ):
            return super().act(observation, task)

        box = control._target_box_reference or {}
        if box.get("anchor_confirmed") or not corroborated_box_row(box):
            return super().act(observation, task)

        box_row_y = float(box["center"][1])
        projection = float(np.cos(box["yaw"]))
        if projection <= 0.95:
            return super().act(observation, task)
        prior = wrapper.initial_y
        requested_shift = (prior - box_row_y) / projection
        slot_tolerance = control.geometry.target_slot_tolerance_m[1]
        if not slot_tolerance < abs(requested_shift) <= 0.010 / projection:
            return super().act(observation, task)

        print(json.dumps({"event": "retain_corroborated_first_row", "step": control.total_steps,
                          "rejected_shift_mm": 1000 * requested_shift}), flush=True)
        wrapper.initial_y = box_row_y
        try:
            return super().act(observation, task)
        finally:
            wrapper.initial_y = prior
