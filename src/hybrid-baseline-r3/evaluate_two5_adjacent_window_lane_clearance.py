"""Reserve separation between two visually selected five-cookie loads."""

import json

import numpy as np

from evaluate_two5_first_window_target_anchor import FirstWindowTargetAnchor, IntegratedFirstWindowTargetAnchor


class AdjacentWindowLaneClearance(FirstWindowTargetAnchor):
    def start_transfer(self):
        super().start_transfer()
        if len(self.plan) != 2 or self.second_column_x is not None:
            return
        first, second = self.plan
        if abs(first["column"] - second["column"]) != 1:
            return

        control = self.transfer.controller
        native_place = control._place_pose
        adjustments = {}

        def place_with_clearance(scene, clearance=0.0):
            position, rotation = native_place(scene, clearance)
            if control.stage != "TRANSPORT" or not control._place_box_frozen or clearance or control._repairing:
                return position, rotation

            batch = control.batch_index
            if batch not in adjustments:
                box = control._target_box_reference or {}
                pads = control._touch(control._obs)
                trustworthy = (box.get("visible") and not box.get("occluded")
                               and float(box.get("confidence") or 0) >= 0.68)
                held = scene.get("held") or {}
                pose_confidence = float(held.get("pose_confidence") or 0)
                if (not trustworthy or held.get("count") != 5 or pose_confidence < 0.65
                        or not 0.85 <= min(pads) <= max(pads) <= 2.5
                        or (batch == 1 and not adjustments.get(0, 0))):
                    adjustments[batch] = 0.0
                else:
                    adjustments[batch] = -0.005 if batch == 0 else -0.004
                    print(json.dumps({
                        "event": "reserve_window_lane_clearance",
                        "step": len(self.trace), "batch": batch,
                        "target_x_m": float(box["center"][0]), "box_confidence": float(box["confidence"]),
                        "pads_n": np.asarray(pads).tolist(), "held_pose_confidence": pose_confidence,
                        "shift_mm": adjustments[batch] * 1000,
                    }), flush=True)

            if not adjustments[batch]:
                return position, rotation
            yaw = float(control._target_box_reference.get("yaw") or 0)
            across = np.array([np.cos(yaw), np.sin(yaw), 0])
            return position + adjustments[batch] * across, rotation

        control._place_pose = place_with_clearance


class IntegratedAdjacentWindowLaneClearance(IntegratedFirstWindowTargetAnchor):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = AdjacentWindowLaneClearance(output=None, active_view=True)
        self.active.reset(self.context)
