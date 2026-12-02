"""Read a confident nonempty small target from the initial public observation."""

import numpy as np
import torch

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from boundary_axis_refinement import refine_target_regions
from public_target_pose_policy import NominalVision
from target_scene_refinement import PublicTargetSceneReader
from target_slot_model import TargetSlotSampler, make_model, tensor


NONEMPTY_THRESHOLD = .95


def supported_target(scene):
    if (scene["instance_count"] != 1 or len(scene["instances"]) != 1
            or scene["count_probability"] < .95):
        return None
    target = scene["instances"][0]
    if (target["desired_count_prediction"] != 10 or target["desired_count_probability"] < .95
            or target.get("geometry_status") != "pale_instance_refined"):
        return None
    return target


class PublicNonemptyRoute:
    """Select a route from RGB and the nominal public-camera projection."""

    def __init__(self, scene_weights, slot_weights):
        self.config = load_config(resource_root() / "configs/cookie_batch.yaml")
        self.scene_reader = PublicTargetSceneReader(scene_weights)
        self.vision = NominalVision(self.config)
        self.sampler = TargetSlotSampler(self.config)
        self.slot_model = make_model()
        self.slot_model.load_state_dict(
            torch.load(slot_weights, map_location="cpu", weights_only=True)["weights"]
        )
        self.slot_model.eval()

    @torch.inference_mode()
    def read(self, observation):
        image = observation["observation.images.front"]
        camera = self.vision._robot_cameras(observation)["front"]
        geometry = self.config.cookie_transfer
        plane = geometry.target_bin_world_position_m[2] + geometry.target_bin_wall_height_m / 2
        scene = refine_target_regions(image, camera, self.scene_reader.read(observation), plane)
        target = supported_target(scene)
        if target is None:
            return {"destination": "baseline", "reason": "unsupported_small_target"}
        yaw = (target["yaw_rad_mod_pi"] + np.pi / 2) % np.pi - np.pi / 2
        patches, valid = self.sampler.sample(image, target["center_xy_m"], yaw)
        if valid.min() < .99:
            return {"destination": "baseline", "reason": "incomplete_public_patches"}
        values = self.slot_model(tensor(patches)).sigmoid().flatten().numpy()
        if values.shape != (10,) or not np.isfinite(values).all():
            raise ValueError("Expected ten finite slot probabilities")
        return {
            "destination": "integrated" if values.max() >= NONEMPTY_THRESHOLD else "baseline",
            "reason": "public_small_target_slot_scores", "slot_probabilities": values.tolist(),
            "public_center_xy_m": target["center_xy_m"], "public_yaw_rad": yaw,
        }
