"""Use local public-RGB target occupancy before inherited remaining-slot planning."""
import copy
import os

import numpy as np
import public_target_pose_policy as target_pose
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from consistent_rim_policy import ConsistentRimDiagnostic
from consistent_rim_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from target_slot_model import TargetSlotSampler, make_model, tensor

__all__ = ["make_candidate", "make_control"]


def update_occupancy(scene, image, predict):
    if scene["instance_count"] != 1 or len(scene["instances"]) != 1:
        return scene, False
    target = scene["instances"][0]
    if (scene["count_probability"] < .95
            or target["desired_count_prediction"] != 10
            or target["desired_count_probability"] < .95
            or target.get("geometry_status") != "pale_instance_refined"):
        return scene, False
    yaw = (target["yaw_rad_mod_pi"] + np.pi / 2) % np.pi - np.pi / 2
    probabilities = np.asarray(predict(image, target["center_xy_m"], yaw))
    if (probabilities.shape != (10,) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Require ten finite local occupancy probabilities")
    if not np.any(probabilities >= .5):
        return scene, False
    result = copy.deepcopy(scene)
    result["instances"][0]["occupied_slot_probabilities"][:10] = probabilities.tolist()
    return result, True


class TargetSlotDiagnostic(ConsistentRimDiagnostic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.slot_sampler = TargetSlotSampler(load_config(resource_root() / "configs/cookie_batch.yaml"))
        self.slot_model = make_model()
        checkpoint = torch.load(os.environ["A3_TARGET_SLOT_WEIGHTS"], map_location="cpu", weights_only=True)
        self.slot_model.load_state_dict(checkpoint["weights"])
        self.slot_model.eval()

    @torch.inference_mode()
    def slot_probabilities(self, image, center, yaw):
        patches, valid = self.slot_sampler.sample(image, center, yaw)
        if valid.min() < .99:
            raise ValueError("Public target patch leaves image")
        return self.slot_model(tensor(patches)).sigmoid().flatten().numpy()

    def start(self, observation):
        previous = target_pose.refine_target_regions
        records = []

        def refine(image, camera, coarse, plane_z):
            scene = previous(image, camera, coarse, plane_z)
            result, enabled = update_occupancy(scene, image, self.slot_probabilities)
            records.append({"enabled": enabled, "original": scene, "updated": result})
            return result

        target_pose.refine_target_regions = refine
        try:
            super().start(observation)
        finally:
            target_pose.refine_target_regions = previous
        self.emit_neural({
            "event": "declare_local_target_slot_occupancy", "measurements": records,
            "enabled": any(record["enabled"] for record in records),
            "input_contract": "Initial native front RGB,public refined box pose,nominal CAD/camera",
            "scope": "Single confident cap10 with supported public rim and predicted nonempty",
            "unchanged": "All source/grasp/transport/placement rules;unsupported and predicted-empty routes",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(TargetSlotDiagnostic)
