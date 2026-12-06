"""Test conditional RGB posture and fresh geometry inside variable-packet transfer."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import source_xy_policy as source_xy
from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_xy_prior import SourceXYPrior
from variable_fill_policy import VariableFillDiagnostic
from variable_neural_geometry import VariableNeuralSourceGeometry


class VariableGeometryDiagnostic(VariableFillDiagnostic):
    enable_variable_geometry = False

    def reset(self, context):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is not None:
            helper.restore()
        self.variable_geometry_helper = None
        self.conditional_reader = None
        self.refresh_rejections = set()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        self.conditional_reader = ConditionalPostureReader(
            os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"],
            os.environ["A3_SOURCE_GRID_WEIGHTS"],
        )
        scores = self.conditional_reader.read(observation)
        endpoints = self.occupancy_reader.last_endpoints
        if not np.allclose(
            endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Presence and conditional posture use different public grids"
            )
        presence = next(
            e["probability"]
            for e in self.events
            if e.get("event") == "initial_rgb_source_occupancy"
        )
        self.emit_neural(
            {
                "event": "initial_public_variable_conditional_posture",
                "enabled": self.enable_variable_geometry,
                "conditional_upright": scores.tolist(),
                "presence_threshold": 0.95,
                "conditional_upright_threshold": 0.98,
                "input_contract": "Public initial RGB; separate presence and posture predictions",
            }
        )
        if self.enable_variable_geometry:
            self.variable_geometry_helper = VariableNeuralSourceGeometry(
                self.inner.controller, endpoints, presence, scores, self.emit_neural
            )

    def maybe_refresh_source(self, observation):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None or not helper.can_refresh(observation):
            return
        presence = self.occupancy_reader.read(observation)
        posture = self.conditional_reader.read(observation)
        endpoints = self.occupancy_reader.last_endpoints
        if not np.allclose(
            endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6
        ):
            raise ValueError("Fresh source models disagree on public grid coordinates")
        if not helper.refresh(observation, endpoints, presence, posture):
            batch = helper.control.batch_index
            if batch not in self.refresh_rejections:
                self.refresh_rejections.add(batch)
                images = self.preserve_refresh_rgb(observation, f"rejected-b{batch}")
                self.emit_neural(
                    {
                        "event": "reject_public_variable_source_refresh",
                        "batch": batch,
                        "reason": helper.last_refresh_rejection,
                        "presence": presence.tolist(),
                        "conditional_upright": posture.tolist(),
                        "endpoints": endpoints.tolist(),
                        "images": images,
                    }
                )
            return
        source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
        images = self.preserve_refresh_rgb(
            observation, f"accepted-b{helper.control.batch_index}"
        )
        self.emit_neural(
            {
                "event": "preserve_public_variable_source_refresh_RGB",
                "batch": helper.control.batch_index,
                "images": images,
            }
        )

    def preserve_refresh_rgb(self, observation, tag):
        directory = Path(os.environ["A3_PUBLIC_FRAME_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        images = {}
        for camera in ("front", "left_wrist"):
            path = directory / f"variable-refresh-{tag}-{camera}.png"
            if path.exists():
                raise FileExistsError("Preserve the exact accepted refresh observation")
            rgb = np.asarray(observation["observation.images." + camera])
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError("Could not preserve public refresh RGB")
            images[camera] = {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        return images

    def act(self, observation, task=""):
        self.maybe_refresh_source(observation)
        return super().act(observation, task)

    def close(self):
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is not None:
            helper.restore()
            self.variable_geometry_helper = None
        super().close()


class EnabledVariableGeometry(VariableGeometryDiagnostic):
    enable_variable_geometry = True


def make_control():
    install_base_geometry_hook()
    return configured(VariableGeometryDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledVariableGeometry)
