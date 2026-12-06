"""Serialize controller decisions derived from public observations for diagnostics."""

from collections.abc import Mapping
import json

import numpy as np


def plain_value(value):
    if isinstance(value, np.ndarray):
        return plain_value(value.tolist())
    if isinstance(value, np.generic):
        return plain_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    raise TypeError(f"Unexpected controller diagnostic type: {type(value).__name__}")


def controller_readout(control):
    fields = (
        "stage", "total_steps", "batch_index", "source_column", "target_column",
        "current_report", "batch_reports", "recovery_events",
    )
    return {key: plain_value(getattr(control, key, None)) for key in fields}


def policy_controller(policy):
    actor = getattr(policy.inner, "policy", None) or getattr(policy.inner, "active", None)
    actor = getattr(actor, "transfer", actor)
    return getattr(actor, "controller", None)


class ControllerReadoutMixin:
    """Add public recovery and packet reports to the saved final trace."""

    @property
    def trace(self):
        trace = super().trace
        control = policy_controller(self)
        if control is None:
            return trace
        return trace + [{"event": "public_controller_readout", **controller_readout(control)}]


class FirstRecoveryDiagnosticMixin(ControllerReadoutMixin):
    """Stop a diagnostic prefix after recovery begins; its score is incomplete."""

    stopped_for_diagnosis = False

    def act(self, observation, task=""):
        action = super().act(observation, task)
        control = policy_controller(self)
        if control is not None and control.stage.startswith("RECOVER"):
            self.stopped_for_diagnosis = True
            print(json.dumps({"event": "diagnostic_first_recovery", **controller_readout(control)},
                             allow_nan=False), flush=True)
        return action

    @property
    def finished(self):
        return self.stopped_for_diagnosis or super().finished
