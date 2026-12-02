"""Test release latching on the same frozen learned placement controller."""

import json

import large_upright_policy as proposal
from placement_residual_policy import PlacementResidualDiagnostic
from public_controller_readout import policy_controller
from tactile_release_latch import TactileReleaseLatch


class TactileReleaseDiagnostic(PlacementResidualDiagnostic):
    release_latch_enabled = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started:
            return
        control = policy_controller(self)
        if control is None or getattr(self, "release_latch", None) is not None:
            return

        def emit(event):
            self.events.append(event)
            print(json.dumps(event), flush=True)

        self.release_latch = TactileReleaseLatch(
            control, self.release_latch_enabled, emit
        )

    def close(self):
        if getattr(self, "release_latch", None) is not None:
            self.release_latch.restore()
            self.release_latch = None
        super().close()


def make_control():
    TactileReleaseDiagnostic.release_latch_enabled = False
    return proposal.make_policy(TactileReleaseDiagnostic)


def make_candidate():
    TactileReleaseDiagnostic.release_latch_enabled = True
    return proposal.make_policy(TactileReleaseDiagnostic)
