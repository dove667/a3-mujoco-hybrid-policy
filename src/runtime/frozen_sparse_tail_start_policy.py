"""Test a rear singleton first in exact-inventory large-box transfers."""

import os

import numpy as np
import variable_fill_policy
from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r3 import FrozenIntegratedTransportDiagnostic
from multitarget_policy import configured
from variable_packet_controller import nominal_target_grid


PRESENCE_MIN = 0.95
VACANCY_MAX = 0.05
TAIL_UPRIGHT_MIN = 0.98
FRONT_UPRIGHT_MAX = 0.20


def supported_tail(operations, presence):
    """Identify a reserved rear slot next to a publicly vacant source slot."""
    first = operations[0]
    slots = first["source"]["indices"]
    if not 3 <= len(slots) <= 5 or slots[-1] % 20 == 19:
        return None
    all_slots = [index for operation in operations for index in operation["source"]["indices"]]
    if len(all_slots) != 20 or set(all_slots) != set(np.flatnonzero(presence >= PRESENCE_MIN)):
        return None
    return slots if presence[slots[-1] + 1] <= VACANCY_MAX else None


def tail_first_operations(operations, presence, upright, grid):
    """Split the first reservation without moving any source or destination slot."""
    slots = supported_tail(operations, presence)
    if slots is None or upright[slots[-1]] < TAIL_UPRIGHT_MIN or min(upright[slots[:-1]]) > FRONT_UPRIGHT_MAX:
        return operations

    first = operations[0]
    column = first["target_column"]
    split = []
    for part in (slice(-1, None), slice(None, -1)):
        indices = slots[part]
        rows = first["target_rows"][part]
        split.append({
            **first,
            "count": len(indices),
            "source": {
                **first["source"],
                "indices": indices,
                "start": indices[0] % 20,
                "confidence": float(min(presence[indices])),
            },
            "target_rows": rows,
            "center_local": grid[column, rows].mean(axis=0).tolist(),
        })
    return [*split, *operations[1:]]


class FrozenSparseTailStartDiagnostic(FrozenIntegratedTransportDiagnostic):
    def start(self, observation):
        original = variable_fill_policy.install_packet_operations

        def install(control, operations, **kwargs):
            if len(control.slots) != 20 or kwargs.get("initial_occupied_count", 0) != 0:
                return original(control, operations, **kwargs)
            presence = np.asarray(next(
                row["probability"] for row in self.events
                if row.get("event") == "initial_rgb_source_occupancy"
            ))
            slots = supported_tail(operations, presence)
            if slots is not None:
                reader = ConditionalPostureReader(
                    os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"],
                    os.environ["A3_SOURCE_GRID_WEIGHTS"],
                )
                upright = reader.read(observation)
                if np.allclose(reader.last_endpoints, self.occupancy_reader.last_endpoints, rtol=0, atol=1e-6):
                    proposal = tail_first_operations(operations, presence, upright, nominal_target_grid(control))
                    if proposal is not operations:
                        operations = proposal
                        self.emit_neural({
                            "event": "schedule_sparse_rear_singleton_first",
                            "prior_first": slots,
                            "new_first": operations[0]["source"]["indices"],
                            "next_slot_presence": float(presence[slots[-1] + 1]),
                            "initial_conditional_upright": upright[slots].tolist(),
                            "target_rows": [operation["target_rows"] for operation in operations[:2]],
                        })
            return original(control, operations, **kwargs)

        variable_fill_policy.install_packet_operations = install
        try:
            super().start(observation)
        finally:
            variable_fill_policy.install_packet_operations = original


def make_candidate():
    install_base_geometry_hook()
    return configured(FrozenSparseTailStartDiagnostic)
