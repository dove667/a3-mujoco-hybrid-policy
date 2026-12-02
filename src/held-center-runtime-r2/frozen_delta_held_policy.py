"""Hold the learned pose correction constant within a public grasp generation."""
import numpy as np

from calibrated_held_policy import CalibratedHeldPose, CalibratedDiagnostic
from held_pose_data import PUBLIC_SHAPES
import large_upright_policy as proposal
from reference_neural_held_pose import NeuralHeldPose
from train_calibration import predict


class FrozenDeltaHeldPose(CalibratedHeldPose):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_delta_key = None
        self.frozen_delta = None

    def predict(self, observation):
        original = NeuralHeldPose.predict(self, observation)
        if original is None or not self.calibration_enabled:
            return original
        center, rotation = original
        control = self.actor.controller
        key = (control.batch_index, self.reference.generation)
        if self.frozen_delta_key != key:
            row = {
                "public": {name: observation[name] for name in PUBLIC_SHAPES},
                "derived_public": {"grasp_reference_eef": self.reference.eef},
                "prediction_center_tool": center,
            }
            self.frozen_delta = predict(self.calibration, row) - center
            self.frozen_delta_key = key
        calibrated = center + self.frozen_delta
        self.emit({
            "event": "supervised_held_center_calibration",
            "correction_mode": "frozen_per_public_grasp",
            "batch": control.batch_index, "controller_step": control.total_steps,
            "public_grasp_generation": self.reference.generation,
            "RGB_center_tool": center.tolist(),
            "calibrated_center_tool": calibrated.tolist(),
            "delta_tool_m": self.frozen_delta.tolist(),
            "input_contract": "public56-plus-frozen-RGB-center3",
        })
        return calibrated, rotation


class FrozenDeltaDiagnostic(CalibratedDiagnostic):
    held_pose_factory = FrozenDeltaHeldPose


def make_candidate():
    return proposal.make_policy(FrozenDeltaDiagnostic)
