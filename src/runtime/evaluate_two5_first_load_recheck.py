"""Apply the existing stationary slip confirmation to an eligible first load."""

from evaluate_two5_airborne_recheck import SLIP_REASON
from evaluate_two5_first_carry_confirmation import FirstCarryConfirmation, FirstCarryRecheck


class FirstLoadRecheck(FirstCarryRecheck):
    def check_before_recovery(self, reason, carrying=False):
        controller = self.controller
        if (
            reason != SLIP_REASON or not carrying or controller.stage != "TRANSPORT"
            or controller.batch_index != 0 or controller._repairing
        ):
            return super().check_before_recovery(reason, carrying)

        if self.pending is not None:
            return None

        observation = controller._obs
        pads = controller._touch(observation)
        wrist_z = float(observation["observation.eef_pose"][2])
        height_error = None if self.hover_z is None else abs(wrist_z - self.hover_z)
        if (
            height_error is None or height_error > 0.020 or 0 in self.used_batches
            or not 0.9 <= min(pads) <= max(pads) <= 4.0
        ):
            self.log("first_load_recheck_declined", height_error_m=height_error,
                     already_used=0 in self.used_batches, pads_n=[float(pad) for pad in pads])
            return self.original_recovery(reason, carrying)

        self.used_batches.add(0)
        self.pending = {
            "step": len(self.trace), "opening": float(observation["observation.state"][7]),
            "samples": [], "last_id": None, "generation": None,
        }
        self.stop_reason = None
        self.log("first_load_recheck_started", height_error_m=height_error)
        return None


class FirstLoadRecheckHybrid(FirstCarryConfirmation):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, FirstCarryRecheck):
            self.close()
            self.controller = FirstLoadRecheck(context)
            self.policy = self.controller
