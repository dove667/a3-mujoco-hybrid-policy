"""Refresh a disjoint final source window using independent public upright scores."""

import os

import numpy as np
import source_xy_policy as source_xy

from corroborated_sparse_inventory import CorroboratedSparseInventory
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from source_xy_prior import SourceXYPrior
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


class CorroboratedFinalSource(CorroboratedSparseInventory):
    def start(self, observation):
        self.final_source_upright_reader = None
        super().start(observation)

    def maybe_refresh_source(self, observation):
        super().maybe_refresh_source(observation)
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None or helper.last_refresh_rejection != "planned_presence_or_posture_uncertain":
            return
        control = helper.control
        batch = control.batch_index
        adapter = getattr(control, "explicit_packet_adapter", None)
        if (adapter is None or adapter.initial_count or control.batch_sizes != [5, 5]
                or batch != 1 or control.stage != "SELECT" or control.ledger["attempts"]
                or len(control.completed_indices) != 5 or not helper.can_refresh(observation)
                or observation.get("safety_stop")):
            return

        motor = len(self.executed_actions)
        rejection = next((row for row in reversed(self.events)
                          if row.get("event") == "reject_public_variable_source_refresh"
                          and row["batch"] == batch), None)
        if rejection is None or rejection["motor_index"] != motor:
            return
        current = packet_indices(control)
        operation = adapter.operation()
        source = operation["source"]
        if current is None or current != tuple(source["indices"]):
            return
        completed = set(control.completed_indices)
        presence = np.asarray(rejection["presence"])
        if max(presence[list(completed)]) > .05 or min(presence[list(current)]) < .95:
            return

        initial = next((row["probability"] for row in self.events
                        if row.get("event") == "initial_rgb_upright_grid"), None)
        if initial is None:
            return
        if self.final_source_upright_reader is None:
            self.final_source_upright_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        fresh = self.final_source_upright_reader.read(observation)
        replacement = self.choose_final_source(
            helper.presence, presence, np.asarray(initial), fresh, completed | set(current), source["column"],
        )
        if replacement is None:
            return

        indices = replacement["indices"]
        posture = np.asarray(rejection["conditional_upright"]).copy()
        posture[indices] = fresh[indices]
        control.ledger["planned_indices"] = list(indices)
        if not helper.refresh(observation, rejection["endpoints"], presence, posture):
            control.ledger["planned_indices"] = list(current)
            return
        operation["source"] = replacement
        control.source_column = replacement["column"]
        control._source_memory.pop(batch, None)
        source_xy.ACTIVE_PRIOR = SourceXYPrior(helper.endpoints, presence)
        self.emit_neural({
            "event": "corroborate_disjoint_final_source_window",
            "batch": batch,
            "previous_indices": list(current),
            "selected_group": replacement,
            "initial_upright_minimum": float(min(np.asarray(initial)[indices])),
            "fresh_upright_minimum": float(min(fresh[indices])),
            "fresh_presence_minimum": float(min(presence[indices])),
        })

    @staticmethod
    def choose_final_source(initial_presence, fresh_presence, initial_upright, fresh_upright, reserved, column):
        candidates = []
        for window in confirmed_windows(initial_presence, 5, .95):
            slots = window["indices"]
            if reserved.intersection(slots) or min(fresh_presence[slots]) < .95:
                continue
            upright = min(float(min(initial_upright[slots])), float(min(fresh_upright[slots])))
            if upright >= .98:
                candidates.append((window["column"] == column, upright, -slots[0], window))
        return max(candidates)[-1] if candidates else None


def make_candidate():
    install_base_geometry_hook()
    return configured(CorroboratedFinalSource)
