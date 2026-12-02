"""Compare matched zero-margin and loaded-closure policies with unchanged arm plans."""

import json

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from public_controller_readout import policy_controller

from loaded_grip_margin import LoadedGripMargin


class LoadedGripDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    closure_margin = 0.0

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started:
            return
        control = policy_controller(self)
        if control is None or getattr(self, "loaded_grip", None) is not None:
            return

        def emit(event):
            self.events.append(event)
            print(json.dumps(event), flush=True)

        self.loaded_grip = LoadedGripMargin(control, self.closure_margin, emit)

    def close(self):
        helper = getattr(self, "loaded_grip", None)
        if helper is not None:
            helper.restore()
            self.loaded_grip = None
        super().close()


def make_control():
    LoadedGripDiagnostic.closure_margin = 0.0
    return proposal.make_policy(LoadedGripDiagnostic)


def make_candidate():
    LoadedGripDiagnostic.closure_margin = 0.006
    return proposal.make_policy(LoadedGripDiagnostic)
