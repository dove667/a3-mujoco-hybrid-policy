"""Try the independently graspable source tail before its adjacent packet."""

import os

import numpy as np

from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control
import variable_fill_policy


__all__ = ["make_candidate", "make_control"]

PRESENCE_MIN = 0.95
TAIL_UPRIGHT_MIN = 0.95
POSTURE_SEPARATION = 0.15


def rear_pair(operations, presence):
    """Find an exact-inventory adjacent pair with a graspable column-end geometry."""
    if len(operations) < 3:
        return None
    first, tail = operations[:2]
    front_ids, tail_ids = (row["source"]["indices"] for row in (first, tail))
    if (
        len(front_ids) != 5 or tail["count"] not in (2, 3, 4)
        or front_ids[-1] + 1 != tail_ids[0] or tail_ids[-1] % 20 != 19
        or first["source"]["column"] != tail["source"]["column"]
        or first["target_column"] != tail["target_column"]
        or first["target_rows"][0] != 0 or first["target_rows"][-1] + 1 != tail["target_rows"][0]
    ):
        return None
    planned = {slot for row in operations for slot in row["source"]["indices"]}
    observed = set(np.flatnonzero(np.asarray(presence) >= PRESENCE_MIN))
    if len(planned) != 20 or planned != observed:
        return None
    return front_ids, tail_ids


def proposed_order(operations, presence, posture):
    pair = rear_pair(operations, presence)
    if pair is None:
        return None
    front_ids, tail_ids = pair
    front_min = float(min(posture[front_ids]))
    tail_min = float(min(posture[tail_ids]))
    if tail_min < TAIL_UPRIGHT_MIN or tail_min - front_min < POSTURE_SEPARATION:
        return None
    return [operations[1], operations[0], *operations[2:]], front_min, tail_min


class RearPacketFirstDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        original_install = variable_fill_policy.install_packet_operations

        def install(control, operations, **kwargs):
            if len(control.slots) == 20 and kwargs.get("initial_occupied_count", 0) == 0:
                presence = next(
                    row["probability"] for row in self.events if row.get("event") == "initial_rgb_source_occupancy"
                )
                if rear_pair(operations, presence) is not None:
                    reader = ConditionalPostureReader(
                        os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"], os.environ["A3_SOURCE_GRID_WEIGHTS"]
                    )
                    posture = reader.read(observation)
                    if not np.allclose(reader.last_endpoints, self.occupancy_reader.last_endpoints, rtol=0, atol=1e-6):
                        raise ValueError("Public source readers disagree on the starting grid")
                    proposal = proposed_order(operations, presence, posture)
                    if proposal is not None:
                        operations, front_min, tail_min = proposal
                        self.emit_neural({
                            "event": "schedule_independently_graspable_rear_packet_first",
                            "prior_first": operations[1]["source"]["indices"],
                            "new_first": operations[0]["source"]["indices"],
                            "prior_first_min_upright": front_min, "new_first_min_upright": tail_min,
                            "target_column": operations[0]["target_column"],
                            "target_rows_kept": [row["target_rows"] for row in operations[:2]],
                        })
            return original_install(control, operations, **kwargs)

        variable_fill_policy.install_packet_operations = install
        try:
            super().start(observation)
        finally:
            variable_fill_policy.install_packet_operations = original_install


def make_candidate():
    install_base_geometry_hook()
    return configured(RearPacketFirstDiagnostic)
