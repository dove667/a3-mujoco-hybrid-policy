"""Compare no retry, disjoint retry and overlap-preserving retry on one frozen parent."""

import json

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from overlapping_source_retry import OverlappingSourceRetryWindows
from public_controller_readout import policy_controller
from retry_source_windows import SourceRetryWindows
from two_attempt_source_retry import TwoAttemptSourceRetryWindows


class RetryComparisonDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    helper_type = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.started
            or self.events[0]["capacity"] != 20
            or self.helper_type is None
            or getattr(self, "source_retry", None) is not None
        ):
            return
        control = policy_controller(self)
        probability = next(
            (r["probability"] for r in self.events
             if r.get("event") == "initial_rgb_source_occupancy"),
            None,
        )
        if control is None or probability is None:
            return

        def emit(event):
            self.events.append(event)
            print(json.dumps(event), flush=True)

        self.source_retry = self.helper_type(control, probability, emit)

    def close(self):
        helper = getattr(self, "source_retry", None)
        if helper is not None:
            helper.restore()
            self.source_retry = None
        super().close()


def make_control():
    RetryComparisonDiagnostic.helper_type = None
    return proposal.make_policy(RetryComparisonDiagnostic)


def make_disjoint():
    RetryComparisonDiagnostic.helper_type = SourceRetryWindows
    return proposal.make_policy(RetryComparisonDiagnostic)


def make_overlap():
    RetryComparisonDiagnostic.helper_type = OverlappingSourceRetryWindows
    return proposal.make_policy(RetryComparisonDiagnostic)


def make_overlap_two():
    RetryComparisonDiagnostic.helper_type = TwoAttemptSourceRetryWindows
    return proposal.make_policy(RetryComparisonDiagnostic)
