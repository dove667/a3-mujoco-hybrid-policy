"""Run an X-template shadow refit inside the unchanged confidence R2 actor."""

import json
import os
from collections import Counter
from pathlib import Path

from confidence_source_policy_r2 import EnabledConfidenceSourceDiagnostic
from dual_target_continuation import install_base_geometry_hook
from grid_runtime import SourceGridReader
from multitarget_policy import configured
from precontact_target_policy import VisionEstimator as LargeVision
from public_controller_readout import plain_value
from source_fit_shadow import SourceFitShadow
from source_scene_probe import SourceSceneProbe

PURE_FIT = None


class ShadowSourceDiagnostic(EnabledConfidenceSourceDiagnostic):
    def start(self, observation):
        endpoints = SourceGridReader(os.environ["A3_SOURCE_GRID_WEIGHTS"]).read(
            observation
        )
        path = (
            Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent / "rgb-x-shadow-fits.jsonl"
        )
        if path.exists():
            raise FileExistsError(path)
        self.shadow_counts = Counter()
        self.shadow_path = path
        self.shadow_original_fit = LargeVision._fit_selected_group

        def probability():
            return next(
                (
                    e["probability"]
                    for e in self.events
                    if e.get("event") == "initial_rgb_source_occupancy"
                ),
                None,
            )

        def emit(row):
            self.shadow_counts[row["status"]] += 1
            with path.open("a") as stream:
                stream.write(json.dumps(plain_value(row)) + "\n")

        shadow = SourceFitShadow(
            self.shadow_original_fit, PURE_FIT, endpoints, probability, emit
        )

        def fit(vision, *args, **kwargs):
            return shadow.fit(vision, *args, **kwargs)

        self.shadow_installed_fit = fit
        LargeVision._fit_selected_group = fit
        super().start(observation)
        self.events.append(
            {
                "event": "initial_public_rgb_x_shadow_template",
                "endpoints": endpoints.tolist(),
                "returned_evidence": "Original fitted object; shadow never used for action",
                "input_contract": "Initial public RGB grid, public occupancy, current RGB and proprioception/contact",
            }
        )

    def close(self):
        installed = getattr(self, "shadow_installed_fit", None)
        if installed is not None:
            if LargeVision._fit_selected_group is not installed:
                raise ValueError("Unexpected concurrent source fitting hook")
            LargeVision._fit_selected_group = self.shadow_original_fit
            self.shadow_installed_fit = None
            self.events.append(
                {
                    "event": "public_rgb_x_shadow_summary",
                    "counts": dict(self.shadow_counts),
                    "path": str(self.shadow_path),
                    "original_fit_restored": True,
                    "actor_used_shadow": False,
                }
            )
        super().close()


def make_candidate():
    global PURE_FIT
    PURE_FIT = LargeVision._fit_selected_group
    if (
        PURE_FIT.__name__ != "_fit_selected_group"
        or not PURE_FIT.__code__.co_filename.endswith("/two10_inner/perception.py")
    ):
        raise ValueError("Require the pure frozen CAD fit before policy hooks")
    install_base_geometry_hook()
    policy = configured(ShadowSourceDiagnostic)
    output = (
        Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent / "public-control-scenes.jsonl"
    )
    return SourceSceneProbe(policy, output, limit=450)
