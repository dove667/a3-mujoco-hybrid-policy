"""Ablate source-window retry separately from held-center and contact changes."""

import json

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from public_controller_readout import policy_controller

from retry_source_windows import SourceRetryWindows


class SourceRetryDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.started
            or self.events[0]["capacity"] != 20
            or getattr(self, "source_retry", None) is not None
        ):
            return
        control = policy_controller(self)
        probability = next(
            (
                e["probability"]
                for e in self.events
                if e.get("event") == "initial_rgb_source_occupancy"
            ),
            None,
        )
        if control is None or probability is None:
            return

        def emit(event):
            self.events.append(event)
            print(json.dumps(event), flush=True)

        self.source_retry = SourceRetryWindows(control, probability, emit)

    def close(self):
        retry = getattr(self, "source_retry", None)
        if retry is not None:
            retry.restore()
            self.source_retry = None
        super().close()


def make_candidate():
    return proposal.make_policy(SourceRetryDiagnostic)
