"""Test a bounded outward shift for the last packet in a large box."""

from collections.abc import Mapping
import math

import numpy as np

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller


MAX_SHIFT_M = .0025
MIN_WALL_CLEARANCE_M = .0015


def clearance_shift(center_x, inner_half_width, packet_half_width):
    if not all(map(math.isfinite, (center_x, inner_half_width, packet_half_width))):
        return 0.
    if packet_half_width <= 0. or abs(center_x) < .015:
        return 0.
    available = inner_half_width - abs(center_x) - packet_half_width - MIN_WALL_CLEARANCE_M
    return math.copysign(max(0., min(MAX_SHIFT_M, available)), center_x)


class OppositeColumnClearancePolicy(CombinedRecoveryPolicy):
    clearance_hook = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.clearance_hook is not None or getattr(self, "variable_branch", False):
            return
        control = policy_controller(self)
        if (not getattr(control, "is_2x10", False)
                or list(control.batch_sizes) != [5, 5, 5, 5]):
            return
        scene = next((e["refined"] for e in self.events
                     if e.get("event") == "initial_public_target_scene"), None)
        if scene is None or scene["instance_count"] != 1:
            return
        self.install_clearance(control)

    def install_clearance(self, control):
        original = control._place_pose
        recorded = False

        def place_pose(scene, clearance=0.):
            nonlocal recorded
            position, rotation = original(scene, clearance)
            report = control.current_report or {}
            if (control.batch_index != 3 or control.count != 5 or control._repairing
                    or report.get("count_verified") is not True):
                return position, rotation
            box = control._target_box_reference
            center = np.asarray(control._expected_local_center, dtype=float)
            if box is None or center.shape != (3,) or not np.isfinite(center).all():
                return position, rotation
            geometry = control.geometry
            get = geometry.get if isinstance(geometry, Mapping) else lambda k: getattr(geometry, k, None)
            half_size = get("target_bin_half_size_m")
            wall = get("bin_wall_thickness_m")
            yaw = box.get("yaw")
            if half_size is None or wall is None or yaw is None or not math.isfinite(yaw):
                return position, rotation
            inner = float(half_size[0]) - float(wall)
            shift = clearance_shift(center[0], inner, float(control.half_size[0]))
            if abs(shift) < .0001:
                return position, rotation
            control._expected_local_center = center + [shift, 0., 0.]
            if not recorded:
                recorded = True
                self.emit_neural({
                    "event": "offset_final_packet_away_from_occupied_column",
                    "batch": control.batch_index,
                    "shift_x_m": shift,
                    "nominal_wall_margin_m": inner - abs(center[0] + shift) - control.half_size[0],
                })
            world_shift = shift * np.array([math.cos(yaw), math.sin(yaw), 0.])
            return position + world_shift, rotation

        control._place_pose = place_pose
        self.clearance_hook = control, original, place_pose

    def restore_clearance(self):
        if self.clearance_hook is None:
            return
        control, original, wrapper = self.clearance_hook
        if control._place_pose is not wrapper:
            raise RuntimeError("Another component replaced the final-packet placement hook")
        control._place_pose = original
        self.clearance_hook = None

    def reset(self, context):
        self.restore_clearance()
        super().reset(context)

    def close(self):
        self.restore_clearance()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(OppositeColumnClearancePolicy)
