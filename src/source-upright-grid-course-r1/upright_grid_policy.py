"""Select upright source fits from initial RGB without changing verification states."""

import os
import source_xy_policy as xy
from anchor_planning_policy import build_policy
from final_action_recording import install_final_action_recording
from occupancy_planning_policy import (OccupancyPlanningDiagnostic, PlannedSourceWindows,
                                      select_groups_with_rgb_fallback)
from precontact_target_policy import VisionEstimator as LargeVision, fit_boxes_with_precontact_prior
from small_grid_policy import ORIGINAL_RESETS
from upright_grid_runtime import UprightGridReader
from upright_refit import InitialUprightRefit

ACTIVE_REFIT = None
HOOKS_INSTALLED = False


def install_upright_hooks():
    global HOOKS_INSTALLED
    if HOOKS_INSTALLED:
        return
    targets = [(kind, "_inner_base_fit_selected_group" if hasattr(kind, "_inner_base_fit_selected_group")
                else "_fit_selected_group") for kind in ORIGINAL_RESETS]
    targets.append((LargeVision, "_fit_selected_group"))
    originals = {(kind, name): getattr(kind, name) for kind, name in targets}
    for (kind, name), original in originals.items():
        def fit(vision, observation, cameras, centers, indices, source_error,
                allow_tilt=True, original=original):
            raw = original(vision, observation, cameras, centers, indices, source_error, allow_tilt)
            prior = xy.ACTIVE_PRIOR
            if not allow_tilt or ACTIVE_REFIT is None or prior is None:
                return raw
            return ACTIVE_REFIT.apply(
                raw,
                lambda: original(vision, observation, cameras, centers, indices, source_error, False),
                indices, vision.v6_request_stage, observation["observation.force"][12:14],
                prior.probability,
            )
        setattr(kind, name, fit)
    HOOKS_INSTALLED = True


class SmallXYDiagnostic(xy.XYDiagnostic):
    def start(self, observation):
        if self.choose_capacity(observation)[0] == 20:
            # Keep the better established large-box branch while the small correction is tested.
            xy.ACTIVE_PRIOR = None
            OccupancyPlanningDiagnostic.start(self, observation)
        else:
            super().start(observation)


class UprightXYDiagnostic(SmallXYDiagnostic):
    def reset(self, context):
        global ACTIVE_REFIT
        super().reset(context)
        ACTIVE_REFIT = None

    def start(self, observation):
        global ACTIVE_REFIT
        pending = []
        if self.choose_capacity(observation)[0] == 10:
            reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            probability = reader.read(observation)

            def emit(event):
                # Capacity must remain events[0], including fits during initial source selection.
                if self.started:
                    self.events.append(event)
                else:
                    pending.append(event)

            ACTIVE_REFIT = InitialUprightRefit(probability, emit)
        else:
            ACTIVE_REFIT = None
        super().start(observation)
        self.events.extend(pending)
        if ACTIVE_REFIT is not None:
            self.events.append({
                "event": "initial_rgb_upright_grid", "probability": ACTIVE_REFIT.probability.tolist(),
                "cutoff": ACTIVE_REFIT.cutoff, "label_degrees": 3.,
            })

    def close(self):
        if self.started and ACTIVE_REFIT is not None:
            self.events.append({
                "event": "initial_rgb_upright_refit_counts",
                "applied": [{"indices": list(key), "calls": value}
                            for key, value in ACTIVE_REFIT.applied.items()],
            })
        super().close()


def make_candidate():
    xy.install_source_xy_hooks()
    install_upright_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    return install_final_action_recording(build_policy(UprightXYDiagnostic))


def make_baseline():
    xy.install_source_xy_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    return install_final_action_recording(build_policy(SmallXYDiagnostic))
