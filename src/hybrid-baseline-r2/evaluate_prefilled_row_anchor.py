"""Correct a conflicting, unconfirmed target row using the reset front RGB."""

import json

import numpy as np

from audit_prefilled_placement_estimates import PrefilledPlacementAudit, PrefilledPlacementReadout


class AnchoredPrefilledPlacement(PrefilledPlacementReadout):
    def reset(self, context):
        super().reset(context)
        self.corrected_goal = None

    def act(self, observation, task=""):
        if self.transfer is not None:
            controller = self.transfer.policy.active.controller
            goal = controller._placement_goal
            if controller.stage == "PLACE" and goal is not None and goal is not self.corrected_goal:
                self.corrected_goal = goal
                box = controller._target_box_reference
                delta_y = self.initial_y - float(box["center"][1])
                row = np.array([-np.sin(box["yaw"]), np.cos(box["yaw"]), 0.0])
                if not box.get("anchor_confirmed") and 0.003 <= abs(delta_y) <= 0.010 and row[1] > 0.95:
                    pitch = float(np.min(np.diff(np.unique(controller.slots[:, 1]))))
                    correction = float(np.clip(delta_y / row[1], -pitch, pitch))
                    goal[0][:] += correction * row
                    print(json.dumps({
                        "event": "prefilled_row_anchor", "step": len(self.transfer.trace),
                        "disagreement_mm": 1000 * delta_y, "correction_mm": 1000 * correction,
                    }), flush=True)
        return super().act(observation, task)


class PrefilledRowAnchor(PrefilledPlacementAudit):
    prefilled_type = AnchoredPrefilledPlacement
