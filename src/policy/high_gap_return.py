"""Cross above the source box before descending to a newly verified window."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from gap_retry_exclusion import GapRetryExclusion
from gap_window_trial import MIN_VIEW_DISTANCE_M
from multitarget_policy import configured


def high_approach_waypoint(wrist, target, pads):
    """Use the already reached altitude for a long descending traverse."""
    if pads.shape != (2,) or not np.isfinite(np.r_[wrist, target, pads]).all() or max(pads) >= .12:
        return None
    error = wrist - target
    if error[2] < .06 or np.linalg.norm(error[:2]) < MIN_VIEW_DISTANCE_M:
        return None
    return np.r_[target[:2], wrist[2]]


class HighGapReturn(GapRetryExclusion):
    approach_wrapper = None

    def maybe_switch_gap_window(self, observation):
        previous_batch = getattr(self, "gap_replacement_batch", None)
        super().maybe_switch_gap_window(observation)
        if previous_batch is None and getattr(self, "gap_replacement_batch", None) is not None:
            self.restore_high_approach()
            self.install_high_approach(self.variable_geometry_helper.control)

    def install_high_approach(self, control):
        original = control._servo
        batch = control.batch_index
        waypoint = None

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal waypoint
            if control.batch_index != batch or (waypoint is not None and control.stage != "APPROACH"):
                self.restore_high_approach()
                return original(observation, target, rotation, speed, tolerance)
            if control.stage != "APPROACH" or not np.allclose(target, control._high, atol=1e-7, rtol=0):
                return original(observation, target, rotation, speed, tolerance)
            if waypoint is None:
                wrist = np.asarray(observation["observation.eef_pose"])[:3]
                pads = np.asarray(observation["observation.force"])[12:14]
                waypoint = high_approach_waypoint(wrist, target, pads)
                if waypoint is None:
                    self.restore_high_approach()
                    return original(observation, target, rotation, speed, tolerance)
                self.emit_neural({
                    "event": "begin_high_source_window_approach", "batch": batch,
                    "waypoint_m": waypoint.tolist(), "native_height_m": float(target[2]),
                })
            action, reached = original(observation, waypoint, rotation, min(speed, .012), tolerance)
            if reached:
                control._waypoint_reached()
                self.restore_high_approach()
                self.emit_neural({"event": "complete_high_source_window_approach", "batch": batch})
            return action, False

        control._servo = servo
        self.approach_wrapper = control, original, servo

    def restore_high_approach(self):
        if self.approach_wrapper is None:
            return
        control, original, wrapper = self.approach_wrapper
        if control._servo is not wrapper:
            raise RuntimeError("Another component replaced the high approach hook")
        control._servo = original
        self.approach_wrapper = None

    def reset(self, context):
        self.restore_high_approach()
        super().reset(context)

    def close(self):
        self.restore_high_approach()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(HighGapReturn)
