"""Test learned upright proposals on the large branch with native verification."""

import os

import source_xy_policy as xy
import upright_grid_policy as upright
from anchor_planning_policy import build_policy
from final_action_recording import install_final_action_recording
from occupancy_planning_policy import PlannedSourceWindows, select_groups_with_rgb_fallback
from occupancy_runtime import SourceOccupancyReader
from precontact_target_policy import VisionEstimator as LargeVision, fit_boxes_with_precontact_prior
from upright_grid_runtime import UprightGridReader
from upright_refit import InitialUprightRefit

ACTIVE_LARGE = None


class LargeProposalDiagnostic(upright.UprightXYDiagnostic):
    proposal_cutoff = .9

    def reset(self, context):
        global ACTIVE_LARGE
        super().reset(context)
        ACTIVE_LARGE = None

    def start(self, observation):
        global ACTIVE_LARGE
        pending = []
        if self.choose_capacity(observation)[0] == 20:
            probability = UprightGridReader(
                os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"]
            ).read(observation)
            presence = SourceOccupancyReader(
                os.environ["A3_SOURCE_OCCUPANCY_WEIGHTS"]
            ).read(observation)

            def emit(event):
                if self.started:
                    self.events.append(event)
                else:
                    pending.append(event)

            refit = InitialUprightRefit(probability, emit, cutoff=self.proposal_cutoff)
            ACTIVE_LARGE = refit, presence
        else:
            ACTIVE_LARGE = None
        super().start(observation)
        self.events.extend(pending)
        if ACTIVE_LARGE is not None:
            self.events.append({
                "event": "large_initial_rgb_upright_proposal",
                "cutoff": self.proposal_cutoff, "presence_cutoff": .95,
                "scope": "uncertain initial pose proposal; native fit confidence and grasp checks retained",
            })


class StrictLargeProposal(LargeProposalDiagnostic):
    proposal_cutoff = .98


def make_policy(kind):
    xy.install_source_xy_hooks()
    upright.install_upright_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    original = LargeVision._fit_selected_group

    def fit(vision, observation, cameras, centers, indices, source_error, allow_tilt=True):
        raw = original(vision, observation, cameras, centers, indices, source_error, allow_tilt)
        if not allow_tilt or ACTIVE_LARGE is None:
            return raw
        refit, presence = ACTIVE_LARGE
        return refit.apply(
            raw,
            lambda: original(
                vision, observation, cameras, centers, indices, source_error, False
            ),
            indices, vision.v6_request_stage, observation["observation.force"][12:14],
            presence,
        )

    LargeVision._fit_selected_group = fit
    return install_final_action_recording(build_policy(kind))


def make_relaxed():
    return make_policy(LargeProposalDiagnostic)


def make_strict():
    return make_policy(StrictLargeProposal)
