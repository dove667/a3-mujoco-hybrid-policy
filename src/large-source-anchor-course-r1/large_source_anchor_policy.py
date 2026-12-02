"""Ablate source/grasp-anchored placement for initially refitted large packets."""

import os
import large_upright_policy as proposal
from anchored_planning import SourceAnchorPlanning
from grid_runtime import SourceGridReader
from public_controller_readout import policy_controller


def initially_refitted(events, indices):
    return any(
        event.get("event") == "initial_rgb_upright_refit"
        and event.get("stage") == "SELECT"
        and event.get("indices") == list(indices)
        for event in events
    )


class QualifiedSourceAnchor(SourceAnchorPlanning):
    def capture(self):
        indices = self.control.ledger["planned_indices"]
        if self.control.count != 5 or not initially_refitted(self.events, indices):
            return False
        return super().capture()


class LargeAnchoredDiagnostic(proposal.LargeProposalDiagnostic):
    def reset(self, context):
        super().reset(context)
        self.large_source_anchor = None
        self.large_initial_endpoints = None

    def start(self, observation):
        super().start(observation)
        self.large_initial_endpoints = (
            SourceGridReader(os.environ["A3_SOURCE_GRID_WEIGHTS"]).read(observation)
            if self.events[0]["capacity"] == 20 else None
        )

    def ensure_anchor(self):
        if (
            not self.started or self.events[0]["capacity"] != 20
            or getattr(self, "large_source_anchor", None) is not None
        ):
            return
        control = policy_controller(self)
        auxiliary = getattr(self, "auxiliary", None)
        if control is None or auxiliary is None:
            return
        self.large_source_anchor = QualifiedSourceAnchor(
            control, auxiliary.vision, self.reference,
            self.large_initial_endpoints, self.events.append,
        )
        self.large_source_anchor.events = self.events

    def act(self, observation, task=""):
        self.ensure_anchor()
        action = super().act(observation, task)
        self.ensure_anchor()
        return action

    def close(self):
        if getattr(self, "large_source_anchor", None) is not None:
            self.large_source_anchor.restore()
            self.large_source_anchor = None
        super().close()


def make_candidate():
    return proposal.make_policy(LargeAnchoredDiagnostic)
