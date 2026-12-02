"""Apply frozen public-state center calibration inside the existing learned pose module."""
import json
import os
from pathlib import Path

import numpy as np
import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from held_pose_data import PUBLIC_SHAPES
from reference_neural_held_pose import NeuralHeldPose
from train_calibration import predict


def load_calibration(path):
    model = json.loads(Path(path).read_text())
    if model["input_contract"] != "public56-plus-frozen-RGB-center3":
        raise ValueError("Unexpected calibration feature contract")
    for name, shape in [("mean", (59,)), ("scale", (59,)), ("coefficient_yz_mm", (60, 2))]:
        array = np.asarray(model[name])
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Invalid calibration parameters")
    if np.any(np.asarray(model["scale"]) <= 0) or not 0 < model["maximum_delta_norm_m"] <= .008:
        raise ValueError("Calibration scale or correction bound is invalid")
    return model


class CalibratedHeldPose(NeuralHeldPose):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calibration = load_calibration(os.environ["A3_HELD_CENTER_CALIBRATION_WEIGHTS"])
        self.calibration_enabled = os.environ.get("A3_HELD_CALIBRATION_ENABLE", "1") == "1"

    def predict(self, observation):
        original = super().predict(observation)
        if original is None or not self.calibration_enabled:
            return original
        center, rotation = original
        row = {
            "public": {key: observation[key] for key in PUBLIC_SHAPES},
            "derived_public": {"grasp_reference_eef": self.reference.eef},
            "prediction_center_tool": center,
        }
        calibrated = predict(self.calibration, row)
        control = self.actor.controller
        self.emit({
            "event": "supervised_held_center_calibration",
            "batch": control.batch_index, "controller_step": control.total_steps,
            "RGB_center_tool": center.tolist(), "calibrated_center_tool": calibrated.tolist(),
            "delta_tool_m": (calibrated - center).tolist(),
            "input_contract": "public56-plus-frozen-RGB-center3",
        })
        return calibrated, rotation


class CalibratedDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    held_pose_factory = CalibratedHeldPose


def make_candidate():
    return proposal.make_policy(CalibratedDiagnostic)
