"""Expose and compare legacy versus effective fixed planning horizons."""

import os

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from evaluate_planned_source_windows import PlannedSourceWindows
from public_controller_readout import policy_controller

from effective_policy_horizon import wrap_start_transfer

HORIZON = 12000


class HorizonDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    @property
    def trace(self):
        rows = super().trace
        active = getattr(self.inner, "active", None)
        startup = getattr(active, "policy_horizon_event", None)
        if startup is not None:
            rows = rows + [startup]
        control = policy_controller(self)
        if control is not None:
            rows = rows + [
                {
                    "event": "effective_controller_horizon_readout",
                    "max_steps": control.max_steps,
                    "total_steps": control.total_steps,
                    "remaining_steps": control.remaining_steps,
                    "A3_POLICY_MAX_STEPS": os.environ.get("A3_POLICY_MAX_STEPS"),
                }
            ]
        return rows


def require_unpatched_controller():
    if getattr(PlannedSourceWindows.start_transfer, "_effective_horizon", None):
        raise RuntimeError("Use one declared policy factory per evaluation process")


def make_control():
    require_unpatched_controller()
    os.environ.pop("A3_POLICY_MAX_STEPS", None)
    return proposal.make_policy(HorizonDiagnostic)


def make_candidate():
    require_unpatched_controller()
    os.environ["A3_POLICY_MAX_STEPS"] = str(HORIZON)
    PlannedSourceWindows.start_transfer = wrap_start_transfer(
        PlannedSourceWindows.start_transfer,
        HORIZON,
    )
    return proposal.make_policy(HorizonDiagnostic)
