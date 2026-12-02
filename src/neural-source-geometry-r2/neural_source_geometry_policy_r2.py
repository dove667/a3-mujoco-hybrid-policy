"""Compare bounded neural source geometry within the same confidence R2 system."""

import os
from pathlib import Path

import large_upright_policy as upright
from confidence_source_policy_r2 import EnabledConfidenceSourceDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from neural_source_geometry import NeuralSourceGeometry
from public_controller_readout import policy_controller
from source_scene_probe import SourceSceneProbe


class NeuralGeometryDiagnostic(EnabledConfidenceSourceDiagnostic):
    enable_neural_geometry = False

    def reset(self, context):
        super().reset(context)
        self.neural_source_geometry = None
        self.neural_source_declared = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started or getattr(self, "neural_source_declared", False):
            return
        control = policy_controller(self)
        if control is None:
            return
        active = upright.ACTIVE_LARGE
        presence = next(
            (
                e["probability"]
                for e in self.events
                if e.get("event") == "initial_rgb_source_occupancy"
            ),
            None,
        )
        endpoints = getattr(self, "large_initial_endpoints", None)
        ready = active is not None and presence is not None and endpoints is not None
        self.neural_source_declared = True
        self.events.append(
            {
                "event": "initial_public_neural_source_geometry",
                "ready": ready,
                "enabled": self.enable_neural_geometry,
                "endpoints": None if endpoints is None else endpoints.tolist(),
                "presence": presence,
                "upright": None if active is None else active[0].probability.tolist(),
                "presence_threshold": 0.95,
                "upright_threshold": 0.98,
                "max_control_steps": 80,
                "minimum_near_views": 2,
                "input_contract": "Existing initial RGB models and own controller state",
            }
        )
        if ready and self.enable_neural_geometry:
            self.neural_source_geometry = NeuralSourceGeometry(
                control, endpoints, presence, active[0].probability, self.emit_neural
            )

    def emit_neural(self, event):
        self.events.append(
            {
                **event,
                "motor_index": len(self.executed_actions),
                "timing_basis": "Zero-based next final returned motor command",
            }
        )

    def close(self):
        helper = getattr(self, "neural_source_geometry", None)
        if helper is not None:
            helper.restore()
            self.neural_source_geometry = None
        super().close()


class EnabledNeuralGeometryDiagnostic(NeuralGeometryDiagnostic):
    enable_neural_geometry = True


def make_control():
    install_base_geometry_hook()
    return configured(NeuralGeometryDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledNeuralGeometryDiagnostic)


def make_probe():
    output = (
        Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent / "public-control-scenes.jsonl"
    )
    return SourceSceneProbe(make_candidate(), output, limit=500)
