"""Test 1 mm outward from nominal for one vacant column in a prefilled box."""

import numpy as np

import nonempty_spacing_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_packet_spacing import NonemptyPacketSpacing
from prefilled_wall_clearance_policy import inward_offset
from source_reassociation_policy import SourceReassociationDiagnostic
from stable90_policy import make_candidate as make_control


OUTWARD_M = .001
MIN_WALL_MARGIN_M = .002


def placement_offset(control, occupancy):
    baseline = inward_offset(control, occupancy, .002)
    if baseline == 0:
        return baseline
    operation = control.explicit_packet_adapter.operations[0]
    inner_half_x = (float(control.geometry.target_bin_half_size_m[0])
                    - float(control.geometry.bin_wall_thickness_m))
    nominal_x = float(operation["center_local"][0])
    outward = float(-np.copysign(OUTWARD_M, baseline))
    margin = inner_half_x - abs(nominal_x + outward) - float(control.half_size[0])
    return outward if margin >= MIN_WALL_MARGIN_M else baseline


class OutwardPrefilledSpacing(NonemptyPacketSpacing):
    def __init__(self, control, occupancy, emit):
        self.lateral_shift = placement_offset(control, occupancy)
        self.shift_reported = False
        super().__init__(control, occupancy, emit)

    def place_pose(self, scene, clearance=0.):
        position, orientation = super().place_pose(scene, clearance)
        if self.lateral_shift == 0:
            return position, orientation
        control = self.control
        yaw = float(control._target_box_reference.get("yaw", 0.))
        delta = self.lateral_shift * np.array([np.cos(yaw), np.sin(yaw), 0.])
        control._expected_local_center = np.asarray(control._expected_local_center) + [
            self.lateral_shift, 0., 0.,
        ]
        if not self.shift_reported:
            self.shift_reported = True
            self.emit({
                "event": "apply_prefilled_lateral_offset",
                "controller_step": control.total_steps,
                "local_x_shift_m": self.lateral_shift,
                "world_shift_m": delta.tolist(),
                "minimum_outward_nominal_wall_margin_m": MIN_WALL_MARGIN_M,
            })
        return np.asarray(position) + delta, orientation


class OutwardPrefilledDiagnostic(SourceReassociationDiagnostic):
    def start(self, observation):
        previous = nonempty_spacing_policy.NonemptyPacketSpacing
        nonempty_spacing_policy.NonemptyPacketSpacing = OutwardPrefilledSpacing
        try:
            super().start(observation)
        finally:
            nonempty_spacing_policy.NonemptyPacketSpacing = previous


def make_candidate():
    install_base_geometry_hook()
    return configured(OutwardPrefilledDiagnostic)
