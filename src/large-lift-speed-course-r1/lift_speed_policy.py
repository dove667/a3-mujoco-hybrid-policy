"""Test slower source lifts while preserving grasp and placement decisions."""

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from public_controller_readout import policy_controller


def install_lift_speed_cap(control, cap):
    """Limit only source lift translation; return a restoration callback."""
    original = control._servo

    def servo(observation, target, rotation, speed=0.004, tolerance=0.0025):
        if control.stage in {"TRIAL_LIFT", "LIFT"}:
            speed = min(speed, cap)
        return original(observation, target, rotation, speed, tolerance)

    control._servo = servo

    def restore():
        control._servo = original

    return restore


class SlowerLargeLift(parent.ReplanGatedCenteredDiagnostic):
    lift_cap = 0.0022

    def reset(self, context):
        super().reset(context)
        self.restore_lift_speed = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started or self.events[0]["capacity"] != 20:
            return
        control = policy_controller(self)
        if control is None or self.restore_lift_speed is not None:
            return
        self.restore_lift_speed = install_lift_speed_cap(control, self.lift_cap)
        self.events.append({
            "event": "source_lift_speed_cap",
            "meters_per_control_step": self.lift_cap,
            "stages": ["TRIAL_LIFT", "LIFT"],
            "basis": "Public bilateral contact with fixed closure can still lose payload during rise",
        })

    def close(self):
        if getattr(self, "restore_lift_speed", None) is not None:
            self.restore_lift_speed()
            self.restore_lift_speed = None
        super().close()


class SlowerLargeLift18(SlowerLargeLift):
    lift_cap = 0.0018


def make_cap22():
    return proposal.make_policy(SlowerLargeLift)


def make_cap18():
    return proposal.make_policy(SlowerLargeLift18)
