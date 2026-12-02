"""Test an initial public RGB XY prior on small and large source alignment."""

import os
from collections import Counter

import evaluate_two10_column_anchor as large_anchor
from anchor_planning_policy import build_policy
from occupancy_planning_policy import (OccupancyPlanningDiagnostic, make_candidate as make_occupancy_candidate,
                                      PlannedSourceWindows, select_groups_with_rgb_fallback)
from final_action_recording import install_final_action_recording
from grid_runtime import SourceGridReader
from occupancy_runtime import SourceOccupancyReader
from precontact_target_policy import VisionEstimator as LargeVision, fit_boxes_with_precontact_prior
from small_grid_policy import ORIGINAL_RESETS
from source_xy_prior import SourceXYPrior

ACTIVE_PRIOR = None
COUNTS = Counter()
HOOKS_INSTALLED = False


def apply_prior(scene, observation, request):
    if ACTIVE_PRIOR is not None:
        ACTIVE_PRIOR.apply(scene, observation, request)
        COUNTS[ACTIVE_PRIOR.last_reason] += 1
    return scene


def install_source_xy_hooks():
    global HOOKS_INSTALLED
    if HOOKS_INSTALLED:
        return
    # Small estimators can inherit each other; clipping to the same interval is idempotent.
    originals = {kind: kind.estimate for kind in ORIGINAL_RESETS}
    for kind, original in originals.items():
        def estimate(self, observation, request, original=original):
            return apply_prior(original(self, observation, request), observation, request)
        kind.estimate = estimate

    original_large = large_anchor.AnchoredInner.estimate_with_anchor

    def estimate_large(self, observation, request):
        # Apply last, after the original large-source X prior.
        return apply_prior(original_large(self, observation, request), observation, request)

    large_anchor.AnchoredInner.estimate_with_anchor = estimate_large
    HOOKS_INSTALLED = True


class XYDiagnostic(OccupancyPlanningDiagnostic):
    def reset(self, context):
        global ACTIVE_PRIOR
        super().reset(context)
        ACTIVE_PRIOR = None
        COUNTS.clear()

    def start(self, observation):
        global ACTIVE_PRIOR
        endpoints = SourceGridReader(os.environ["A3_SOURCE_GRID_WEIGHTS"]).read(observation)
        probability = SourceOccupancyReader(os.environ["A3_SOURCE_OCCUPANCY_WEIGHTS"]).read(observation)
        ACTIVE_PRIOR = SourceXYPrior(endpoints, probability)
        super().start(observation)
        self.events.append({
            "event": "initial_rgb_source_xy_prior",
            "endpoints": endpoints.tolist(), "occupancy_threshold": .95,
            "half_width_m": ACTIVE_PRIOR.half_width,
            "scope": "source pregrasp only; existing visual states and force/count verification retained",
        })

    def close(self):
        if self.started:
            self.events.append({"event": "source_xy_prior_counts", "counts": dict(COUNTS)})
        super().close()


def make_candidate():
    install_source_xy_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    return install_final_action_recording(build_policy(XYDiagnostic))


def make_baseline():
    global ACTIVE_PRIOR
    ACTIVE_PRIOR = None
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    return install_final_action_recording(make_occupancy_candidate())
