"""Keep the previous pitch-gated yaw when the entire source starts upright."""

import os

import numpy as np

from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from integrated_box_recovery import IntegratedBoxRecovery
from multitarget_policy import configured
from pitch_gated_target_yaw import PitchGatedTargetYaw


DENSE_SOURCE_PRESENCE = .95
UPRIGHT_SOURCE_POSTURE = .98


class DenseUprightTargetYaw(IntegratedBoxRecovery):
    fully_upright_source = False

    def reset(self, context):
        self.fully_upright_source = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.events[0]["capacity"] != 20:
            return
        presence = next((row["probability"] for row in self.events
                         if row.get("event") == "initial_rgb_source_occupancy"), None)
        scores = np.asarray(presence, dtype=float)
        endpoints = getattr(self.occupancy_reader, "last_endpoints", None)
        if (scores.shape != (80,) or not np.isfinite(scores).all()
                or min(scores) < DENSE_SOURCE_PRESENCE or endpoints is None):
            return

        reader = ConditionalPostureReader(os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"],
                                         os.environ["A3_SOURCE_GRID_WEIGHTS"])
        upright = reader.read(observation)
        matching_grid = np.allclose(endpoints, reader.last_endpoints, rtol=0., atol=1e-6)
        minimum = float(min(upright))
        self.fully_upright_source = bool(matching_grid and minimum >= UPRIGHT_SOURCE_POSTURE)
        self.emit_neural({
            "event": "check_initial_dense_source_posture_for_yaw",
            "matching_grid": bool(matching_grid),
            "minimum_upright": minimum,
            "use_pitch_gate": self.fully_upright_source,
        })

    def allow_initial_yaw(self, control):
        if self.fully_upright_source:
            return PitchGatedTargetYaw.allow_initial_yaw(self, control)
        return super().allow_initial_yaw(control)


def make_candidate():
    install_base_geometry_hook()
    return configured(DenseUprightTargetYaw)
