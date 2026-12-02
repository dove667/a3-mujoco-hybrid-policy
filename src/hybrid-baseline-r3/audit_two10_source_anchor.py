"""Check a learned reset pose as a column anchor beyond source column one."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from fit_source import LABEL_CENTER, LABEL_SCALE, crop, make_model
from v10_leaves_17e0363838a9.two10_inner.perception import VisionEstimator
from visual_regrasp_goal import PITCH_M


class LearnedSourceAnchor:
    def __init__(self, config, weights):
        self.config = config
        self.model = make_model().eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def read(self, observation):
        image = observation["observation.images.front"]
        pixels = torch.from_numpy(crop(image[:, :, ::-1])).permute(2, 0, 1).float()[None] / 255
        self.pose = self.model(pixels)[0].numpy() * LABEL_SCALE + LABEL_CENTER

    def group_xy(self, column, start, count):
        x, y, yaw = self.pose
        layout = np.asarray(self.config.cookie_transfer.cookie_source_positions_m)
        columns = np.unique(layout[:, 0])
        lateral_m = columns[column - 1] - columns[0]
        longitudinal_m = (start + (count - 1) / 2 - 2) * PITCH_M
        cross = np.array([np.cos(yaw), np.sin(yaw)])
        along = np.array([-np.sin(yaw), np.cos(yaw)])
        return np.array([x, y]) + lateral_m * cross + longitudinal_m * along


class SourceAnchorReadout:
    action_mode = "joint_position"

    def __init__(self, weights, column, count):
        config = load_config(resource_root() / "configs/cookie_2x10.yaml")
        self.anchor = LearnedSourceAnchor(config, weights)
        self.vision = VisionEstimator(config)
        self.column = column
        self.count = count
        self.indices = list(range(20 * (column - 1), 20 * (column - 1) + count))

    def reset(self, context):
        self.vision.reset(context)
        self.finished = False

    def act(self, observation, task=""):
        self.anchor.read(observation)
        self.learned_xy = self.anchor.group_xy(self.column, 0, self.count)
        group = self.vision.estimate(observation, {
            "stage": "SELECT", "batch_index": 0, "source_column": self.column,
            "source_start_index": 0, "count": self.count,
            "requested_indices": self.indices, "planned_indices": self.indices,
        })["group"]
        self.rgb_xy = np.asarray(group["center"][:2])
        self.rgb_confidence = float(group["confidence"])
        self.finished = True
        return observation["observation.state"].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("seed", type=int)
    parser.add_argument("column", type=int, choices=(2, 3))
    parser.add_argument("count", type=int)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runner = make_cookie_benchmark(
        "2x10", profile=args.profile, source_column=str(args.column), first_grasp="random",
        prompt_style="task", max_steps=3200,
    )
    actor = SourceAnchorReadout(args.weights, args.column, args.count)
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(OnDemandCameraPolicy(actor, env), args.seed, env=env)
    finally:
        env.close()
    if args.count != (result.randomization["first_grasp_count"] or 10):
        raise ValueError("Requested group does not match the native plan")
    truth = np.asarray(result.randomization["cookie_positions"])[actor.indices, :2].mean(0)
    with args.output.open("x") as stream:
        json.dump({
            "seed": args.seed, "column": args.column,
            "learned_xy_m": actor.learned_xy.tolist(), "rgb_xy_m": actor.rgb_xy.tolist(),
            "rgb_confidence": actor.rgb_confidence, "native_xy_m": truth.tolist(),
            "learned_error_mm": ((actor.learned_xy - truth) * 1000).tolist(),
            "rgb_error_mm": ((actor.rgb_xy - truth) * 1000).tolist(),
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
