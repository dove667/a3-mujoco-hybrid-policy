"""Attach bounded large-box placement residuals to the frozen gated system."""

import os

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from placement_chooser import PlacementChooser
from placement_offset import PlacementOffsetHook


class PlacementResidualDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def reset(self, context):
        if getattr(self, "placement_offset", None) is not None:
            self.placement_offset.restore()
        self.placement_offset = None
        super().reset(context)
        mode = os.environ.get("A3_RL_STOCHASTIC", "0")
        if mode not in {"0", "1"}:
            raise ValueError("A3_RL_STOCHASTIC must be0 or1")
        self.placement_chooser = PlacementChooser(
            os.environ["A3_PLACEMENT_RL_WEIGHTS"], stochastic=mode == "1",
            sampling_seed=int(os.environ.get("A3_RL_SAMPLING_SEED", "0")))

    def ensure_anchor(self):
        super().ensure_anchor()
        anchor = getattr(self, "large_source_anchor", None)
        if anchor is not None and self.placement_offset is None:
            self.placement_offset = PlacementOffsetHook(
                anchor.control, self.placement_chooser, self.events.append)

    def close(self):
        if getattr(self, "placement_offset", None) is not None:
            self.placement_offset.restore()
            self.placement_offset = None
        super().close()


def make_candidate():
    return proposal.make_policy(PlacementResidualDiagnostic)
