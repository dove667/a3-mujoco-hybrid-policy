"""Compare alternate initial source fits without changing the returned fit."""

import os
import numpy as np
import upright_grid_policy as upright
import source_xy_policy as xy
from occupancy_planning_policy import PlannedSourceWindows, select_groups_with_rgb_fallback
from precontact_target_policy import fit_boxes_with_precontact_prior
from anchor_planning_policy import build_policy
from final_action_recording import install_final_action_recording
from precontact_target_policy import VisionEstimator as LargeVision
from upright_grid_runtime import UprightGridReader

ACTIVE = None


class ProposalAudit(upright.UprightXYDiagnostic):
    def start(self, observation):
        global ACTIVE
        ACTIVE = {
            "probability": UprightGridReader(
                os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"]
            ).read(observation),
            "events": [],
        }
        super().start(observation)
    def close(self):
        if getattr(self, "started", False) and ACTIVE is not None:
            self.events.extend(ACTIVE["events"])
            ACTIVE["events"].clear()
        super().close()


def make_policy():
    xy.install_source_xy_hooks()
    upright.install_upright_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    original = LargeVision._fit_selected_group

    def fit(vision, observation, cameras, centers, indices, source_error, allow_tilt=True):
        raw = original(vision, observation, cameras, centers, indices, source_error, allow_tilt)
        if ACTIVE is not None and allow_tilt and len(ACTIVE["events"]) < 6:
            flat = original(vision, observation, cameras, centers, indices, source_error, False)
            scores = ACTIVE["probability"][np.asarray(indices, dtype=int)]
            ACTIVE["events"].append({
                "event": "initial_large_source_upright_proposal_audit",
                "indices": list(map(int, indices)),
                "minimum_upright_probability": float(min(scores)),
                "raw": None if raw is None else {
                    key: raw.get(key) for key in (
                        "center", "tilt_deg", "confidence", "tilt_verified", "edge_residual_px"
                    )
                },
                "upright": None if flat is None else {
                    key: flat.get(key) for key in (
                        "center", "tilt_deg", "confidence", "tilt_verified", "edge_residual_px"
                    )
                },
                "scope": "alternate fit diagnostic; original raw fit returned unchanged",
            })
        return raw

    LargeVision._fit_selected_group = fit
    return install_final_action_recording(build_policy(ProposalAudit))
