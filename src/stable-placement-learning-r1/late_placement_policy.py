"""Attach late placement decisions to the stronger supervised source policy."""

import first_retry_policy
import large_upright_policy
import unified_visual_capacity_policy
from public_controller_readout import policy_controller

from late_placement_offset import LatePlacementOffsetHook


class ZeroLatePlacementDiagnostic(first_retry_policy.FirstRetryDiagnostic):
    replace_x = True
    retry_first = True

    def reset(self, context):
        helper = getattr(self, "late_placement_offset", None)
        if helper is not None:
            helper.restore()
        self.late_placement_offset = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            self.late_placement_offset is not None
            or not self.started
            or self.events[0]["capacity"] != 20
        ):
            return
        control = policy_controller(self)
        if control is not None and hasattr(control, "_place_pose"):
            self.late_placement_offset = LatePlacementOffsetHook(
                control, lambda features: {"action": 0}, self.events.append
            )

    def close(self):
        helper = getattr(self, "late_placement_offset", None)
        if helper is not None:
            helper.restore()
            self.late_placement_offset = None
        super().close()


def make_zero():
    unified_visual_capacity_policy.UNIFIED_PROMPT = "Fill in the box"
    return large_upright_policy.make_policy(ZeroLatePlacementDiagnostic)
