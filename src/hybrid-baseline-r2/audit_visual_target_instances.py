"""Fit target-sized rims from public images and test localization in two-box scenes."""

import argparse
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from v10_leaves_17e0363838a9.two5_inner.perception import VisionEstimator, _project, _rot_z


def plane_point(pixel, camera, shape, height):
    h, w = shape[:2]
    f = h / 2 / np.tan(np.deg2rad(camera["fovy"]) / 2)
    ray = camera["rotation"] @ [(pixel[0] - (w - 1) / 2) / f, -(pixel[1] - (h - 1) / 2) / f, -1]
    distance = (height - camera["pos"][2]) / ray[2]
    return (camera["pos"] + ray * distance)[:2]


def rim_score(pose, camera, corners, target_z, mask):
    world = corners @ _rot_z(pose[2]).T + [*pose[:2], target_z]
    pixels, depth = _project(world, camera, mask.shape)
    if np.min(depth) <= 0:
        return 0.0
    polygon = cv2.convexHull(np.rint(pixels).astype(np.int32))
    fit = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(fit, polygon, 1)
    intersection = int(np.sum(fit & mask))
    union = int(np.sum(fit | mask))
    return intersection / max(1, union)


def target_instances(image, camera, scene, *, wrist=False):
    pixels = image.astype(np.int16)
    values = pixels.max(axis=2)
    gray = (np.ptp(pixels, axis=2) < 38) & (values > 65) & (values < 250) & (pixels[:, :, 2] + 10 >= pixels[:, :, 0])
    contours, _ = cv2.findContours(gray.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    half = np.asarray(scene.target_bin_half_size_m) + scene.bin_wall_thickness_m
    wall_height = scene.target_bin_wall_height_m
    target_z = scene.source_wall_base_z_m - 0.00025
    corners = np.asarray(list(product((-half[0], half[0]), (-half[1], half[1]), (0, wall_height))))
    hypotheses = []
    for contour in contours:
        area = cv2.contourArea(contour)
        width, height = cv2.boundingRect(contour)[2:]
        limits = (16000, 228, 220) if wrist else (3300, 100, 75)
        if not (180 <= area <= limits[0] and 17 <= width <= limits[1] and 14 <= height <= limits[2]):
            continue
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        moments = cv2.moments(contour)
        centroid = [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]
        center = plane_point(centroid, camera, image.shape, target_z + 0.5 * wall_height)
        estimate = np.r_[center, 0.0]
        for span, step, angles in (
            (0.045, 0.009, (-0.16, 0.0, 0.16)),
            (0.010, 0.0025, (-0.06, 0.0, 0.06)),
        ):
            offsets = np.arange(-span, span + step / 2, step)
            poses = [estimate + offset for offset in product(offsets, offsets, angles)]
            score, estimate = max(
                ((rim_score(pose, camera, corners, target_z, mask), pose) for pose in poses),
                key=lambda item: item[0],
            )
        if score >= 0.65:
            hypotheses.append({"pose": estimate.tolist(), "contour_iou": score, "visible_px": area})
    return sorted(hypotheses, key=lambda item: -item["contour_iou"])


class ResetDetector:
    action_mode = "joint_position"

    def __init__(self, config):
        self.config = config

    def reset(self, context):
        self.vision = VisionEstimator(self.config)
        self.vision.reset(context)
        self.finished = False

    def act(self, observation, task=""):
        self.vision.estimate(observation, {"stage": "SELECT", "source_column": 1, "count": 5})
        image = observation["observation.images.front"]
        self.detections = target_instances(image, self.vision.last_cameras["front"], self.vision.scene)
        self.finished = True
        return observation["observation.state"].copy()


class ActiveDetector(ResetDetector):
    action_mode = "cartesian_delta"

    def __init__(self, config, image_y):
        super().__init__(config)
        self.image_y = image_y

    def reset(self, context):
        super().reset(context)
        self.step = 0
        self.target = None
        self.achieved = None
        self.stop_reason = None

    def act(self, observation, task=""):
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        opening = observation["observation.state"][[7, 15]]
        action = np.zeros(14, dtype=float)
        action[[6, 13]] = 2 * opening - 1
        request = {"stage": "TARGET_OBSERVE", "source_column": 1, "count": 5, "force_refit": True}
        if self.target is None:
            public_scene = self.vision.estimate(observation, request)
            front = observation["observation.images.front"]
            wrist_image = observation["observation.images.left_wrist"]
            cameras = self.vision.last_cameras
            instances = target_instances(front, cameras["front"], self.vision.scene)
            primary = np.asarray(public_scene["target_box"]["center"])
            centers = [item["pose"][:2] for item in instances[:2]]
            aim = np.mean(centers, axis=0) if len(centers) == 2 else primary[:2]
            desired_pixel = (np.array(wrist_image.shape[:2][::-1]) - 1) * [0.5, self.image_y]
            footprint = plane_point(desired_pixel, cameras["left_wrist"], wrist_image.shape, primary[2])
            shift = aim - footprint
            self.target = wrist.copy()
            self.target[:2] += shift * min(1.0, 0.22 / max(np.linalg.norm(shift), 1e-9))

        delta = self.target - wrist
        distance = float(np.linalg.norm(delta))
        max_pad = max(observation["observation.force"][12:14])
        if distance <= 0.003 or self.step >= 60 or max_pad > 0.35:
            self.vision.estimate(observation, request)
            self.wrist_image = observation["observation.images.left_wrist"].copy()
            self.detections = target_instances(
                self.wrist_image,
                self.vision.last_cameras["left_wrist"], self.vision.scene, wrist=True,
            )
            self.stop_reason = "reached" if distance <= 0.003 else "touch" if max_pad > 0.35 else "view_timeout"
            self.achieved = wrist.tolist()
            self.finished = True
        else:
            action[:3] = delta * min(0.55, 0.007 / distance) / self.config.cartesian_translation_scale_m
        self.step += 1
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", nargs=2, action="append", required=True, metavar=("PROFILE", "SEED"))
    parser.add_argument("--active", action="store_true")
    parser.add_argument("--wrist-image-y", type=float, default=0.5)
    args = parser.parse_args()
    if not 0.15 <= args.wrist_image_y <= 0.85:
        parser.error("Expected a normalized wrist image row between 0.15 and 0.85")
    cv2.setNumThreads(1)
    results = []
    for profile, seed_text in args.scene:
        seed = int(seed_text)
        runner = make_cookie_benchmark("two-boxes", profile=profile, prompt_style="task", max_steps=3200)
        env = runner.create_env(render_cameras=False)
        actor = ActiveDetector(runner.config, args.wrist_image_y) if args.active else ResetDetector(runner.config)
        try:
            episode = runner.run_episode(OnDemandCameraPolicy(actor, env), seed, env=env)
            actual = env.data.xpos[[env._target_bin_body, env._spare_body], :2].copy()
        finally:
            env.close()
        estimates = np.array([candidate["pose"][:2] for candidate in actor.detections])
        if args.active:
            location = args.output.with_name(f"{args.output.stem}-{seed}-left_wrist.png")
            Image.fromarray(actor.wrist_image).save(location)
        nearest = [float(err) for err in np.min(np.linalg.norm(actual[:, None] - estimates[None], axis=-1), axis=1) * 1000] if len(estimates) else None
        results.append({"seed": seed, "profile": profile, "detections": actor.detections,
                        "truth_xy_m": actual.tolist(), "nearest_center_error_mm": nearest,
                        "steps": episode.steps, "stop_reason": getattr(actor, "stop_reason", None),
                        "wrist_world_m": getattr(actor, "achieved", None)})
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
