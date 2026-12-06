"""Apply the native near-target speed throughout a verified dual-box descent."""

import numpy as np

from dual_spare_lane_clearance import DualSpareLaneClearance
from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller


NEAR_TARGET_SPEED = .0012


class DualStableDescent(DualSpareLaneClearance):
    def ensure_anchor(self):
        super().ensure_anchor()
        if self.spare_lane_target is None or not self.continuation_installed:
            return
        control = policy_controller(self)
        if (control is None or tuple(getattr(control, "public_target_columns", ())) != COLUMNS
                or getattr(control, "_dual_stable_descent_installed", False)):
            return
        original = control._servo
        logged = False

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal logged
            report = control.current_report or {}
            if (control.stage == "PLACE" and control.batch_index == 2
                    and self.routed_target != self.spare_lane_target
                    and control.count == 5 and not control._repairing
                    and report.get("grasp_verified") is True
                    and report.get("count_verified") is True
                    and speed > NEAR_TARGET_SPEED):
                pads = np.asarray(observation["observation.force"])[12:14]
                if np.isfinite(pads).all() and .25 <= min(pads) <= max(pads) <= 2.5:
                    if not logged:
                        logged = True
                        self.emit_neural({
                            "event": "limit_verified_dual_third_descent_speed",
                            "batch": 2,
                            "native_speed_m": speed,
                            "limited_speed_m": NEAR_TARGET_SPEED,
                            "pads_n": pads.tolist(),
                        })
                    speed = NEAR_TARGET_SPEED
            return original(observation, target, rotation, speed, tolerance)

        control._servo = servo
        control._dual_stable_descent_installed = True


def make_candidate():
    install_base_geometry_hook()
    return configured(DualStableDescent)
