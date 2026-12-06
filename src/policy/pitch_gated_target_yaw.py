"""Use the first verified transport's tool orientation to gate initial target yaw."""

import math

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured


# Midpoint between the observed native 15° and 35° transportation postures.
MIN_TRANSPORT_PITCH_DEG = 25


class PitchGatedTargetYaw(CombinedRecoveryPolicy):
    transport_yaw_allowed = None

    def reset(self, context):
        self.transport_yaw_allowed = None
        super().reset(context)

    def allow_initial_yaw(self, control):
        if self.transport_yaw_allowed is not None:
            return self.transport_yaw_allowed
        observation = control._obs
        if observation is None or "observation.eef_pose" not in observation:
            return False
        _, rotation = control._snapshot_pose(observation)
        vertical_component = abs(float(rotation[2, 2]))
        if not math.isfinite(vertical_component):
            return False
        pitch_deg = math.degrees(math.asin(min(1.0, vertical_component)))
        self.transport_yaw_allowed = pitch_deg >= MIN_TRANSPORT_PITCH_DEG
        self.emit_neural({
            "event": "decide_initial_target_yaw_from_transport_pitch",
            "batch": control.batch_index,
            "pitch_deg": pitch_deg,
            "minimum_pitch_deg": MIN_TRANSPORT_PITCH_DEG,
            "accepted": self.transport_yaw_allowed,
            "motor": control.total_steps,
        })
        return self.transport_yaw_allowed


def make_candidate():
    install_base_geometry_hook()
    return configured(PitchGatedTargetYaw)
