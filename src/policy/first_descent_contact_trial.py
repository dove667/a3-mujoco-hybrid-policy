"""Test a single retreated retry after an early first-placement pad force rise."""

from statistics import median

import numpy as np

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_contact_recovery import PlacementContactRecovery
from public_controller_readout import policy_controller


class FirstDescentContactRecovery(PlacementContactRecovery):
    MIN_LIFT_M = .004
    MAX_LIFT_M = .006
    REFERENCE_SAMPLES = 4
    MAX_MONITORED_STEPS = 12
    PAD_FORCE_RISE_N = 1.0
    RETREAT_POSITION_GAIN = .5
    MAX_RETREAT_ACTION = .16

    def __init__(self, control, emit):
        self.first_descent_step = None
        self.reference_peaks = []
        super().__init__(control, .002, emit)

    def recover_step(self, observation, pads):
        retreat, _, correction, _, started, stage = self.recovery
        action, reached = super().recover_step(observation, pads)
        if self.recovery is None:
            return action, reached

        position = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        waypoint = retreat if stage == "raise" else retreat + correction
        delta = self.RETREAT_POSITION_GAIN * (waypoint - position)
        action = np.asarray(action).copy()
        action[:3] = np.clip(delta / self.control.translation_scale,
                             -self.MAX_RETREAT_ACTION, self.MAX_RETREAT_ACTION)
        if self.control.total_steps == started:
            self.emit({
                "event": "command_first_contact_retreat",
                "translation_action": action[:3].tolist(),
                "upward_travel_m": float(retreat[2] - position[2]),
            })
        return action, reached

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        if (control.stage != "PLACE" or control.batch_index != 0 or control.count != 5
                or control._repairing or control._placement_goal is None
                or report.get("count_verified") is not True or report.get("attempt") is None):
            self.attempt = self.recovery = None
            return self.original(observation, target, rotation, speed, tolerance)

        key = (control.batch_index, report["attempt"])
        if key != self.attempt:
            self.attempt = key
            self.first_descent_step = control.total_steps
            self.reference_peaks.clear()
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        if self.recovery is not None:
            if pads.shape != (2,) or not np.isfinite(pads).all():
                return self.abandon("Placement retreat lost public pad force readings")
            return self.recover_step(observation, pads)

        elapsed = control.total_steps - self.first_descent_step
        if (elapsed >= self.MAX_MONITORED_STEPS or key in self.retried
                or pads.shape != (2,) or not np.isfinite(pads).all()):
            return self.original(observation, target, rotation, speed, tolerance)
        peak = float(max(pads))
        if elapsed < self.REFERENCE_SAMPLES:
            if elapsed == len(self.reference_peaks):
                self.reference_peaks.append(peak)
        elif (len(self.reference_peaks) == self.REFERENCE_SAMPLES
                and min(pads) >= .1 and peak >= median(self.reference_peaks) + self.PAD_FORCE_RISE_N
                and (control._target_box_reference or {}).get("anchor_confirmed")
                and control._target_clear_pose is not None):
            self.emit({
                "event": "detect_first_descent_pad_force_rise",
                "batch": 0,
                "descent_step": elapsed,
                "baseline_pad_peak_n": median(self.reference_peaks),
                "public_pads_n": pads.tolist(),
            })
            return self.begin(observation, pads)
        return self.original(observation, target, rotation, speed, tolerance)


class FirstDescentContactTrial(CombinedRecoveryPolicy):
    first_descent_recovery = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.first_descent_recovery is not None:
            return
        control = policy_controller(self)
        initial = next((row["refined"] for row in self.events
                        if row.get("event") == "initial_public_target_scene"), None)
        if control is None or initial is None or initial["instance_count"] != 1:
            return
        capacity = len(getattr(control, "slots", ()))
        if capacity not in (10, 20) or list(getattr(control, "batch_sizes", ())) != [5] * (capacity // 5):
            return
        target, = initial["instances"]
        occupancy = target["occupied_slot_probabilities"][:capacity]
        if len(occupancy) == capacity and all(score < .05 for score in occupancy):
            self.first_descent_recovery = FirstDescentContactRecovery(control, self.emit_neural)
            self.emit_neural({"event": "enable_first_descent_contact_recovery"})

    def restore_first_descent_recovery(self):
        if self.first_descent_recovery is not None:
            self.first_descent_recovery.restore()
            self.first_descent_recovery = None

    def reset(self, context):
        self.restore_first_descent_recovery()
        super().reset(context)

    def close(self):
        self.restore_first_descent_recovery()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(FirstDescentContactTrial)
