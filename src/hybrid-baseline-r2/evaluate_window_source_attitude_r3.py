"""Test the sensitivity of the first distributed grasp to a large visual row lean."""

import json

import numpy as np

from evaluate_confirmed_staged_inventory import IntegratedConfirmedStagedInventory
from evaluate_staged_inventory_approach import StagedApproachWindowTransfer


class SourceAttitudeWindow(StagedApproachWindowTransfer):
    def start_transfer(self):
        super().start_transfer()
        control = self.transfer.controller
        apply_geometry = control._apply_group_geometry
        first = self.plan[0]
        confirmed_views = {
            view["camera"] for view in first["views"]
            if view.get("state") == "present" and view.get("count_interval") == [5, 5]
        }

        def check_large_lean(group):
            raw_rotation = np.asarray(group.get("rotation", np.eye(3)), dtype=float)
            up = raw_rotation[:, 2]
            row_lean = float(np.degrees(np.arctan2(up[1], max(up[2], 0.1))))
            if control.batch_index != 0 or control.source_column != 1 or not group.get("tilt_verified"):
                return apply_geometry(group)
            reported_tilt = float(group.get("tilt_deg", 0.0))
            use_level = (
                len(confirmed_views & {"front", "left_wrist"}) == 2
                and abs(row_lean) >= 20 and up[2] > 0
            )
            print(json.dumps({
                "event": "window_source_attitude", "step": len(self.trace),
                "reported_tilt_deg": reported_tilt, "row_lean_deg": row_lean,
                "confidence": float(group.get("confidence", 0.0)),
                "used_level": bool(use_level),
            }), flush=True)
            return apply_geometry({**group, "tilt_verified": False} if use_level else group)

        control._apply_group_geometry = check_large_lean


class IntegratedWindowSourceAttitude(IntegratedConfirmedStagedInventory):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = SourceAttitudeWindow(output=None, active_view=True)
        self.active.reset(self.context)
