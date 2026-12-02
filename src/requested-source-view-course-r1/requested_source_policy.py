"""Isolate requested-window reobservation in the gated centered hybrid."""

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from public_controller_readout import policy_controller
from requested_source_view import install_requested_source_view


class RequestedSourceDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def reset(self, context):
        super().reset(context)
        self.restore_source_view = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started or self.events[0]["capacity"] != 20:
            return
        control = policy_controller(self)
        if control is not None and self.restore_source_view is None:
            self.restore_source_view = install_requested_source_view(control, self.events.append)

    def close(self):
        if getattr(self, "restore_source_view", None) is not None:
            self.restore_source_view()
            self.restore_source_view = None
        super().close()


def make_candidate():
    return proposal.make_policy(RequestedSourceDiagnostic)
