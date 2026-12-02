"""Measure source-window selection after a closed-loop camera repositioning."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from audit_available_source_columns import read_source_groups
from audit_source_windows_new_view import measure
from camera_observation import OnDemandCameraPolicy
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class SourceViewPolicy:
    action_mode = "cartesian_delta"
    max_move_steps = 32

    def __init__(self, output):
        self.output = output
        self.config = load_config(resource_root() / "configs/cookie_batch.yaml")

    def reset(self, context):
        self.context = context
        self.finished = False
        self.target = None
        self.modified_views = {}
        self.trajectory = []

    def capture(self, name, observation, error):
        vision = VisionEstimator(self.config)
        vision.reset(self.context)
        readings = read_source_groups(vision, observation, range(16))
        for camera in ("front", "left_wrist"):
            rgb = observation[f"observation.images.{camera}"]
            if not np.any(rgb):
                raise ValueError(f"Empty {camera} image")
            if self.output is not None:
                Image.fromarray(rgb).save(self.output / f"{name}-{camera}.png")
        self.modified_views[name] = {"position_error_m": error, "readings": readings}

    def act(self, observation, task=""):
        pose = np.asarray(observation["observation.eef_pose"][:7], dtype=float)
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        action = np.zeros(14, dtype=float)
        state = observation["observation.state"]
        action[[6, 13]] = 2 * np.asarray([state[7], state[15]]) - 1
        if self.target is None:
            self.capture("initial", observation, 0.0)
            self.target = pose[:3] + [0.060, 0.035, 0.0]
            self.rotation = pose[3:7].copy()
        error = self.target - pose[:3]
        distance = float(np.linalg.norm(error))
        angular = np.empty(3)
        mujoco.mju_subQuat(angular, self.rotation, pose[3:7])
        angle = float(np.linalg.norm(angular))
        self.trajectory.append({"wrist_xyz_m": pose[:3].tolist(), "distance_m": distance,
                                "angular_error_rad": angle, "pads_n": pads.tolist()})
        if distance < 0.0025 and angle < 0.04:
            self.capture("lateral", observation, distance)
            self.finished = True
        elif max(pads) > 0.35 or len(self.trajectory) >= self.max_move_steps:
            self.finished = True
        else:
            action[:3] = error * min(0.55, 0.007 / max(distance, 1e-9)) / self.config.cartesian_translation_scale_m
            action[3:6] = angular * min(0.35, 0.04 / max(angle, 1e-9)) / self.config.cartesian_rotation_scale_rad
        return action


class SourceViewReadout:
    def __init__(self):
        self.mask = None
        self.initial_mask = None

    def add_frame(self, observation, action, info, **kwargs):
        self.mask = np.asarray(info["cookies_in_source_mask"], dtype=bool)
        if self.initial_mask is None:
            self.initial_mask = self.mask.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cross-column", "partial-gaps"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    runner = make_cookie_benchmark(args.task, profile=args.profile, prompt_style="task", max_steps=500)
    env = runner.create_env(render_cameras=False)
    policy = SourceViewPolicy(args.output)
    diagnostic = SourceViewReadout()
    try:
        result = runner.run_episode(OnDemandCameraPolicy(policy, env), args.seed, env=env, diagnostic=diagnostic)
    finally:
        env.close()
    if diagnostic.mask is None:
        raise ValueError("Native diagnostic did not report source membership")
    same_inventory = bool(np.array_equal(diagnostic.initial_mask, diagnostic.mask))
    if not same_inventory:
        raise ValueError("Viewing motion changed which objects were in the source")
    # The ground-truth mask is read after all policy steps, only for this report.
    policy.mask = diagnostic.mask
    choices = {"initial": measure(policy, ["initial"], agreement=1),
               "any_view": measure(policy, policy.modified_views, agreement=1)}
    with (args.output / "report.json").open("x") as stream:
        json.dump({
            "seed": args.seed, "task": args.task, "profile": args.profile, "steps": result.steps,
            "reached_lateral": "lateral" in policy.modified_views, "inventory_unchanged": same_inventory,
            "trajectory": policy.trajectory, **choices,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
