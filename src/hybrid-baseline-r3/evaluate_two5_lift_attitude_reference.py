"""Use stable lift attitude to correct the held rotation used in second placement."""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_cross_column as evaluation
from evaluate_two5_airborne_recheck import SecondBatchCarryRecheck


class LiftAttitudeReference(SecondBatchCarryRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.lift_reference = None
        self.latched_attempt = None
        self.logged_correction = False

    def act(self, observation, task=""):
        controller = self.controller
        if controller.batch_index != 1 or controller._repairing:
            return super().act(observation, task)

        attempt = controller.ledger["attempts"]
        pads = controller._touch(observation)
        opening = float(observation["observation.state"][7])
        stable = 0.9 <= min(pads) <= max(pads) <= 2.7
        if controller.stage == "LIFT" and stable and self.latched_attempt != attempt:
            _, wrist = controller._snapshot_pose(observation)
            self.lift_reference = (wrist[2].copy(), opening)
            self.latched_attempt = attempt
            self.logged_correction = False
            self.log("lift_attitude_reference_latched", opening=opening)
        if self.lift_reference is not None and controller.stage in ("LIFT", "TRANSPORT", "PLACE"):
            if not stable or abs(opening - self.lift_reference[1]) > 0.004:
                self.lift_reference = None
                self.log("lift_attitude_reference_lost", opening=opening)
        return super().act(observation, task)

    def estimate(self, observation, request):
        scene = super().estimate(observation, request)
        if self.lift_reference is None or request["stage"] not in ("LIFT", "TRANSPORT", "INNER_TARGET_VIEW"):
            return scene
        held = scene.get("held") or {}
        pose = np.asarray(held.get("rotation_tool"), dtype=float)
        if held.get("pose_confidence", 0.0) < 0.6 or pose.shape != (3, 3) or not np.isfinite(pose).all():
            return scene
        reference = self.lift_reference[0]
        angle = float(np.arccos(np.clip(pose[:, 2] @ reference, -1, 1)))
        if not np.deg2rad(5) <= angle <= np.deg2rad(35):
            return scene
        normal = np.cross(pose[:, 2], reference)
        correction = Rotation.from_rotvec(angle * normal / np.linalg.norm(normal)).as_matrix()
        if not self.logged_correction:
            self.logged_correction = True
            self.log("lift_attitude_rotation_corrected", correction_deg=float(np.rad2deg(angle)))
        return {**scene, "held": {**held, "rotation_tool": correction @ pose}}


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {
        "baseline": SecondBatchCarryRecheck, "candidate": LiftAttitudeReference,
    }[variant]
    evaluation.main()
