"""Rectify a target RGB crop using public learned pose and nominal front calibration."""

import cv2
import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


def nominal_front_camera():
    vision = VisionEstimator(load_config(resource_root() / "configs/cookie_batch.yaml"))
    # The front camera is fixed to the public robot asset, independent of arm joints.
    observation = {"observation.state": np.zeros(16)}
    return vision._robot_cameras(observation)["front"]


def target_crop(image, camera, instance, *, height=128, width=96):
    center = np.asarray(instance["center_xy_m"], dtype=float)
    yaw = float(instance["yaw_rad_mod_pi"])
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(yaw):
        raise ValueError("Require a finite public target pose")
    x, y = np.meshgrid(np.linspace(-.075, .075, width),
                       np.linspace(-.10, .10, height))
    local = np.stack((x, y), axis=-1)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    xy = local @ rotation.T + center
    # One generous nominal plane supports both physical capacities without a task ID.
    points = np.dstack((xy, np.full((height, width), .767)))
    projected = (points - camera["pos"]) @ camera["rotation"]
    depth = np.maximum(-projected[..., 2], 1e-6)
    source_h, source_w = image.shape[:2]
    focal = source_h / 2 / np.tan(np.deg2rad(camera["fovy"]) / 2)
    u = (source_w - 1) / 2 + focal * projected[..., 0] / depth
    v = (source_h - 1) / 2 - focal * projected[..., 1] / depth
    valid = ((projected[..., 2] < 0) & (u >= 0) & (u < source_w - 1)
             & (v >= 0) & (v < source_h - 1))
    crop = cv2.remap(image, u.astype(np.float32), v.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return crop, float(valid.mean())
