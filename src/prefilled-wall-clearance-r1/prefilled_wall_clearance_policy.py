"""Test inward placement clearance opposite a filled five-cookie column."""

import numpy as np
import nonempty_spacing_policy
from bounded_payload_policy import BoundedPayloadDiagnostic
from bounded_payload_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_packet_spacing import NonemptyPacketSpacing
from variable_packet_controller import nominal_target_grid

__all__ = ["make_control", "make_inward2", "make_inward4"]

MIN_CONTAINED_COLUMN_GAP_M = 0.002


def inward_offset(control, occupancy, maximum_shift):
    adapter = control.explicit_packet_adapter
    if len(adapter.operations) != 1 or adapter.initial_count != 5:
        return 0.0
    operation = adapter.operations[0]
    destination = operation["target_column"]
    occupied = 1 - destination
    if (operation["count"] != 5 or occupancy[destination].any()
            or not occupancy[occupied].all()):
        return 0.0
    column_x = nominal_target_grid(control)[:, 0, 0]
    separation = float(column_x[occupied] - column_x[destination])
    free_gap = abs(separation) - 2 * float(control.half_size[0])
    shift = min(maximum_shift, max(0.0, free_gap - MIN_CONTAINED_COLUMN_GAP_M))
    return float(np.copysign(shift, separation))


class PrefilledWallSpacing(NonemptyPacketSpacing):
    def __init__(self, control, occupancy, emit, maximum_shift):
        self.inward_shift = inward_offset(control, occupancy, maximum_shift)
        self.inward_reported = False
        super().__init__(control, occupancy, emit)

    def place_pose(self, scene, clearance=0.0):
        position, orientation = super().place_pose(scene, clearance)
        if self.inward_shift == 0.0:
            return position, orientation
        control = self.control
        yaw = float(control._target_box_reference.get("yaw", 0.0))
        delta = self.inward_shift * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        control._expected_local_center = np.asarray(control._expected_local_center) + [
            self.inward_shift, 0.0, 0.0,
        ]
        if not self.inward_reported:
            self.inward_reported = True
            self.emit({
                "event": "apply_prefilled_inward_wall_clearance",
                "controller_step": control.total_steps, "local_x_shift_m": self.inward_shift,
                "world_shift_m": delta.tolist(), "minimum_nominal_column_gap_m": MIN_CONTAINED_COLUMN_GAP_M,
            })
        return np.asarray(position) + delta, orientation


class PrefilledWallClearanceDiagnostic(BoundedPayloadDiagnostic):
    maximum_shift = 0.002

    def start(self, observation):
        previous = nonempty_spacing_policy.NonemptyPacketSpacing

        def spacing(control, occupancy, emit):
            return PrefilledWallSpacing(control, occupancy, emit, self.maximum_shift)

        nonempty_spacing_policy.NonemptyPacketSpacing = spacing
        try:
            super().start(observation)
        finally:
            nonempty_spacing_policy.NonemptyPacketSpacing = previous
        helper = getattr(self, "nonempty_spacing", None)
        self.emit_neural({
            "event": "declare_prefilled_inward_wall_clearance",
            "maximum_shift_m": self.maximum_shift,
            "applied_shift_m": helper.inward_shift if helper is not None else 0.0,
            "scope": "One five-cookie operation in an empty column opposite five occupied slots",
        })


class PrefilledWallClearance4(PrefilledWallClearanceDiagnostic):
    maximum_shift = 0.004


def make_inward2():
    install_base_geometry_hook()
    return configured(PrefilledWallClearanceDiagnostic)


def make_inward4():
    install_base_geometry_hook()
    return configured(PrefilledWallClearance4)
