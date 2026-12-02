"""Use the confirmed first source column to align the second pinch."""

import json

import numpy as np

from evaluate_window_stereo_replacement_anchor_r2 import (
    IntegratedWindowReplacementAnchorR2,
    ReplacementAnchorOnChange,
)
from rank_two_view_source_windows import two_views_agree
from v10_leaves_17e0363838a9.two5_inner.rule_controller import PAD_OFFSET


class ReferencedSecondGrasp(ReplacementAnchorOnChange):
    def select_groups(self):
        self.second_column_x = None
        super().select_groups()
        lateral = self.view.modified_views.get("lateral")
        if lateral is None or len(self.plan) != 2:
            return

        first, second = self.plan
        if self.first_window is None or self.first_window == self.window_key(first):
            return
        if self.choose_visible_window(second) is not None:
            return

        first_indices = set(first["indices"])
        replacements = []
        for row in lateral["readings"]:
            adjacent = row["column"] == second["column"] and abs(row["start"] - second["start"]) == 1
            if not adjacent or first_indices.intersection(row["indices"]) or not two_views_agree(row):
                continue
            measurement = self.choose_visible_window(row)
            if measurement is not None and max(measurement) <= 2.5:
                replacements.append((row, measurement))

        if len(replacements) == 1:
            replacement, (ray_separation, height_spread) = replacements[0]
            self.plan[1] = replacement
            if self.stereo_x is not None:
                # Use calibrated source layout spacing relative to the first observed column.
                lateral_positions = np.unique(np.asarray(self.view.config.cookie_transfer.cookie_source_positions_m)[:, 0])
                between_columns = lateral_positions[replacement["column"] - 1] - lateral_positions[first["column"] - 1]
                self.second_column_x = self.stereo_x + between_columns
            print(json.dumps({
                "event": "replace_second_window_with_stereo",
                "column": second["column"],
                "original_start": second["start"],
                "chosen_start": replacement["start"],
                "ray_separation_mm": ray_separation,
                "height_spread_mm": height_spread,
            }), flush=True)


    def start_transfer(self):
        super().start_transfer()
        if self.second_column_x is None:
            return

        control = self.transfer.controller
        servo = control._servo
        checked = False
        waypoints = []
        started = 0

        def align_second_descent(observation, target, rotation, speed=0.004, tolerance=0.0025):
            nonlocal checked, started
            if control.stage != "DESCEND" or control.batch_index != 1:
                return servo(observation, target, rotation, speed, tolerance)

            if not checked:
                checked = True
                wrist, attitude = control._snapshot_pose(observation)
                pad_x = float((control._pick + control._pick_rotation @ PAD_OFFSET)[0])
                offset = float(self.second_column_x - pad_x)
                pads = control._touch(observation)
                if 0.007 <= abs(offset) <= 0.026 and max(pads) < 0.35:
                    shift = np.array([np.clip(offset, -0.011, 0.011), 0.0, 0.0])
                    raised = wrist + [0.0, 0.0, 0.012]
                    waypoints.extend([(raised, attitude), (raised + shift, attitude)])
                    started = control.total_steps
                    for name in ("_pick", "_preinsert", "_trial", "_high", "_selected_center"):
                        getattr(control, name)[:] += shift
                    print(json.dumps({
                        "event": "align_second_source_from_first_column",
                        "step": len(self.trace),
                        "reference_column_x_m": self.second_column_x,
                        "planned_pad_error_mm": 1000 * offset,
                        "shift_mm": 1000 * float(shift[0]),
                    }), flush=True)
                else:
                    print(json.dumps({
                        "event": "skip_second_column_alignment",
                        "step": len(self.trace),
                        "planned_pad_error_mm": 1000 * offset,
                        "pads_n": np.asarray(pads).tolist(),
                    }), flush=True)

            if not waypoints:
                return servo(observation, target, rotation, speed, tolerance)
            if max(control._touch(observation)) > 0.8 or control.total_steps - started >= 35:
                waypoints.clear()
                control._start_source_recovery("unable to reach the referenced second source column")
                return control._hold(), False

            action, reached = servo(observation, *waypoints[0], 0.003, 0.001)
            if reached:
                waypoints.pop(0)
                control._metric = None
                control._last_progress = control.total_steps
            return action, False

        control._servo = align_second_descent


class IntegratedBoundedSecondColumnGrasp(IntegratedWindowReplacementAnchorR2):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = ReferencedSecondGrasp(output=None, active_view=True)
        self.active.reset(self.context)
