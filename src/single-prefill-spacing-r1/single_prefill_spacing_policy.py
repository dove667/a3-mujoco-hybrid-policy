"""Apply the existing nonempty spacing to one locally confirmed borderline slot."""

import numpy as np

from borderline_prefill_policy import BorderlinePrefillDiagnostic
from borderline_prefill_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_packet_spacing import NonemptyPacketSpacing

__all__ = ["make_candidate", "make_control"]


def first_packet_occupancy(adapter, slot):
    if adapter is None or adapter.initial_count != 1 or not 0 <= slot < 10:
        return None
    column, row = slot % 2, slot // 2
    if row not in (0, 4) or not adapter.operations:
        return None
    first = adapter.operations[0]
    free = [index for index in range(5) if index != row]
    if (first["count"] != 4 or first["target_column"] != column
            or first["target_rows"] != free):
        return None
    occupancy = np.zeros((2, 5), dtype=bool)
    occupancy[column, row] = True
    return occupancy


class SinglePrefillSpacingDiagnostic(BorderlinePrefillDiagnostic):
    def start(self, observation):
        super().start(observation)
        resolved = [row for row in self.events if row.get("event") == "resolve_borderline_prefilled_slot"]
        if len(resolved) != 1 or not self.variable_branch or self.nonempty_spacing is not None:
            return
        control = self.inner.controller
        mask = first_packet_occupancy(getattr(control, "explicit_packet_adapter", None),
                                      resolved[0]["slot"])
        if mask is None:
            return
        helper = NonemptyPacketSpacing(control, mask, self.emit_neural)
        helper.offsets[1:] = 0
        self.nonempty_spacing = helper
        self.emit_neural({
            "event": "install_single_prefill_first_packet_spacing",
            "slot": resolved[0]["slot"],
            "first_local_y_shift_m": float(helper.offsets[0]),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SinglePrefillSpacingDiagnostic)
