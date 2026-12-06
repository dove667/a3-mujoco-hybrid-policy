"""Recover terminal-packet tracking when the empty hand stalls near its pick pose."""

from collections import deque

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from sparse_terminal_opening import SparseTerminalOpeningPolicy
from variable_neural_geometry import packet_indices


TRACKING_GAIN = .8
MAX_TRANSLATION_M = .0022
STALL_SAMPLES = 7


def install_terminal_tracking(control, planned_packet, emit):
    native_servo = control._servo
    history = deque(maxlen=STALL_SAMPLES)
    active = False

    def servo(observation, target, rotation, speed=.004, tolerance=.0025):
        nonlocal active
        action, reached = native_servo(observation, target, rotation, speed, tolerance)
        empty = not any(control.ledger.get(key) for key in (
            "held_indices", "taken_indices", "extracted_candidate_indices",
        ))
        if (control.stage != "DESCEND" or control.batch_index != 0
                or target is not control._pick or packet_indices(control) != planned_packet
                or getattr(control, "_carrying_recovery", False) or not empty or reached):
            history.clear()
            active = False
            return action, reached

        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        position = np.asarray(observation["observation.eef_pose"], dtype=float)[:3]
        error = np.asarray(target, dtype=float) - position
        distance = float(np.linalg.norm(error))
        if pads.shape != (2,) or not np.isfinite(pads).all() or np.max(pads) >= .12 or not 0 < distance <= .004:
            history.clear()
            active = False
            return action, reached

        if not active:
            history.append(distance)
            if (len(history) != STALL_SAMPLES or distance <= tolerance
                    or np.ptp(history) > .0002):
                return action, reached
            active = True
            emit({
                "event": "strengthen_tracking_for_stalled_terminal_sparse_descent",
                "packet_indices": list(planned_packet),
                "distance_m": distance,
                "gain": TRACKING_GAIN,
                "max_translation_m": MAX_TRANSLATION_M,
                "motor": int(control.total_steps),
            })

        correction = error * min(TRACKING_GAIN, MAX_TRANSLATION_M / distance)
        candidate = np.asarray(action).copy()
        candidate[:3] = np.clip(correction / control.translation_scale, -1., 1.)
        return candidate, reached

    control._servo = servo

    def restore():
        if control._servo is not servo:
            raise RuntimeError("The terminal tracking servo was replaced before restoration")
        control._servo = native_servo

    return restore


class SparseTerminalTrackingPolicy(SparseTerminalOpeningPolicy):
    restore_tracking = None

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        if self.opening_packet is not None and control is not None:
            self.restore_tracking = install_terminal_tracking(control, self.opening_packet, self.emit_neural)

    def remove_tracking(self):
        if self.restore_tracking is not None:
            self.restore_tracking()
            self.restore_tracking = None

    def reset(self, context):
        self.remove_tracking()
        super().reset(context)

    def close(self):
        self.remove_tracking()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTerminalTrackingPolicy)
