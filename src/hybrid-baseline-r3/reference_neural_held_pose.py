"""Use a learned payload pose inside the existing public-observation controller."""

import json

import cv2
import numpy as np
import torch
from held_pose_data import PUBLIC_SHAPES, public_features
from held_pose_model import decode_pose
from reference_held_pose_model import ARCHITECTURE, ReferenceHeldPoseModel
from scipy.spatial.transform import Rotation


class PublicGraspReference:
    def __init__(self):
        self.eef = None
        self.low_contact_steps = 0
        self.generation = 0

    def before_action(self, observation):
        force = min(observation["observation.force"][12:14])
        self.low_contact_steps = self.low_contact_steps + 1 if force < .1 else 0
        if self.low_contact_steps >= 3:
            self.eef = None

    def after_action_selection(self, observation, phase):
        if (self.eef is None and min(observation["observation.force"][12:14]) >= .25
                and phase in {"CLOSE", "VERIFY_GRASP", "TRIAL_LIFT", "LIFT"}):
            self.eef = np.asarray(observation["observation.eef_pose"][:7]).copy()
            self.generation += 1


def eligible(control, observation, scene, request, reference):
    held = scene.get("held") or {}
    report = control.current_report or {}
    if (reference.eef is None or request.get("stage") not in {"TRIAL_LIFT", "LIFT", "TRANSPORT", "PLACE"}
            or control._repairing or report.get("grasp_verified") is not True
            or held.get("count") != control.count or float(held.get("count_confidence") or 0) < .65
            or float(held.get("pose_confidence") or 0) < .6):
        return False
    pads = np.asarray(observation["observation.force"])[12:14]
    opening = float(observation["observation.state"][7])
    measured = report.get("measured_gripper_opening")
    return (measured is not None and np.isfinite(pads).all() and np.isfinite(opening)
            and control._stable_force <= min(pads) <= max(pads) <= 2.2
            and abs(pads[0] - pads[1]) <= .25 and abs(opening - measured) <= .0015)


class NeuralHeldPose:
    def __init__(self, actor, reference, checkpoint_path, emit):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != ARCHITECTURE or checkpoint["feature_contract"] != "public56-v1":
            raise ValueError("Require the factorized public-reference checkpoint")
        with torch.random.fork_rng(devices=[]):
            self.model = ReferenceHeldPoseModel(checkpoint["mode"]).eval()
        self.model.load_state_dict(checkpoint["weights"])
        self.actor, self.reference, self.emit = actor, reference, emit
        self.vision = actor.policy.vision
        self.original = self.vision.estimate
        self.anchor = None
        self.key = None
        self.last_logged_measurement = None
        self.vision.estimate = self.estimate

    def restore(self):
        self.vision.estimate = self.original

    @torch.inference_mode()
    def predict(self, observation):
        row = {"public": {key: observation[key] for key in PUBLIC_SHAPES},
               "derived_public": {"grasp_reference_eef": self.reference.eef}}
        features = torch.from_numpy(public_features(row))[None]
        images = None
        if self.model.mode == "rgb":
            images = torch.cat([torch.from_numpy(cv2.resize(np.asarray(
                observation[f"observation.images.{camera}"]), (128, 128))).permute(2, 0, 1)
                for camera in ("front", "left_wrist")])[None].float() / 255
        center, rotation = decode_pose(self.model(features, images))
        center, rotation = center[0].numpy(), rotation[0].numpy()
        if (not np.isfinite(center).all() or not np.isfinite(rotation).all()
                or np.linalg.norm(center) > .10 or abs(np.linalg.det(rotation) - 1) > .01):
            return None
        return center, rotation

    def estimate(self, observation, request):
        scene = self.original(observation, request)
        return self.estimate_scene(scene, observation, request)

    def estimate_scene(self, scene, observation, request):
        control = self.actor.controller
        if not eligible(control, observation, scene, request, self.reference):
            return scene
        held = scene["held"]
        width = held.get("width_m")
        if width is None or not np.isfinite(width) or width <= 0:
            return scene
        prediction = self.predict(observation)
        if prediction is None:
            return scene
        center, rotation = prediction
        key = (control.batch_index, self.reference.generation)
        if self.key != key:
            self.key, self.anchor = key, (center.copy(), rotation.copy())
        slip = float(np.linalg.norm(center - self.anchor[0]))
        slip_angle = float(np.linalg.norm(Rotation.from_matrix(self.anchor[1].T @ rotation).as_rotvec()))
        # Public cookie CAD dimensions; packet width remains independently observed.
        half = (.025, float(width) / 2, .0125)
        corners = np.array([[x, y, z] for x in (-half[0], half[0])
                            for y in (-half[1], half[1]) for z in (-half[2], half[2])]) @ rotation.T + center
        measurement = f"reference_nn:{key[0]}:{key[1]}:{held.get('measurement_id') or control.total_steps}"
        if measurement != self.last_logged_measurement:
            self.last_logged_measurement = measurement
            event = {"event": "reference_neural_payload_pose", "step": control.total_steps,
                "batch": control.batch_index, "stage": control.stage, "measurement_id": measurement,
                "center_tool": center.tolist(), "rotation_tool": rotation.tolist(), "slip_m": slip,
                "raw_center_tool": np.asarray(held.get("center_tool")).tolist(),
                "raw_rotation_tool": np.asarray(held.get("rotation_tool")).tolist(),
                "raw_slip_m": held.get("slip_m"), "visibility_gate": float(held["pose_confidence"])}
            self.emit(event)
            print(json.dumps(event), flush=True)
        revised = {**held, "center_tool": center, "rotation_tool": rotation,
            "bounds_tool": np.column_stack((corners.min(0), corners.max(0))),
            "slip_m": slip, "slip_rad": slip_angle, "measurement_id": measurement,
            "geometry_generation": f"reference_nn:{key[0]}:{key[1]}", "geometry_method": ARCHITECTURE,
            "reason": "learned pose composed with public grasp reference",
            "confidence_basis": "existing RGB visibility gate and verified stable bilateral grip"}
        for name in ("residual_px", "iou", "uncertainty_m"):
            revised.pop(name, None)
        return {**scene, "held": revised, "slip_m": slip}
