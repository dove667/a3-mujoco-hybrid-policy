"""Test additional wrist views of source windows with the same frozen scene."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.contracts import LEFT_JOINTS
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from audit_available_source_columns import read_source_groups
from rank_two_view_source_windows import choose_windows, two_views_agree
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


VIEW_OFFSETS_M = {"initial": (0.0, 0.0, 0.0), "lateral": (0.060, 0.035, 0.0),
                  "far_lateral": (0.100, 0.045, 0.015)}


class SourceViewSweep:
    action_mode = "joint_position"

    def __init__(self, output):
        self.output = output
        self.modified_views = {}
        self.mask = None

    def bind_env(self, env):
        self.env = env

    def reset(self, context):
        self.context = context
        self.finished = False

    def act(self, observation, task=""):
        env = self.env
        data = env.data
        state = data.qpos.copy()
        saved_render = env.render_cameras
        addresses = [int(env.model.joint(name).qposadr.item()) for name in LEFT_JOINTS]
        start = np.asarray(observation["observation.eef_pose"][:7], dtype=float)
        wrist_site = env._eef_sites[0]
        vision_config = load_config(resource_root() / "configs/cookie_batch.yaml")
        try:
            env.render_cameras = True
            for name, offset in VIEW_OFFSETS_M.items():
                data.qpos[:] = state
                target = start[:3] + offset
                if name != "initial":
                    data.qpos[addresses] = env.solve_ik(target, start[3:7], state[addresses])
                mujoco.mj_forward(env.model, data)
                error = float(np.linalg.norm(data.site_xpos[wrist_site] - target))
                if error > 0.0025:
                    self.modified_views[name] = {"position_error_m": error, "readings": []}
                    continue
                observed = env._observation()
                for camera in ("front", "left_wrist"):
                    pixels = observed[f"observation.images.{camera}"]
                    if not np.any(pixels):
                        raise ValueError(f"Camera {camera} was empty at {name}")
                    Image.fromarray(pixels).save(self.output / f"{name}-{camera}.png")
                vision = VisionEstimator(vision_config)
                vision.reset(self.context)
                readings = read_source_groups(vision, observed, range(16))
                self.modified_views[name] = {"position_error_m": error, "readings": readings}
        finally:
            env.render_cameras = saved_render
            data.qpos[:] = state
            mujoco.mj_forward(env.model, data)
        self.finished = True
        return observation["observation.state"].copy()

    def add_frame(self, observation, action, info, **kwargs):
        self.mask = np.asarray(info["cookies_in_source_mask"], dtype=bool)


def measure(sweep, camera_names, agreement):
    support = {}
    for name in camera_names:
        for row in sweep.modified_views[name]["readings"]:
            if two_views_agree(row):
                key = row["column"], row["start"]
                support.setdefault(key, []).append(row)
    candidates = [rows[0] for rows in support.values() if len(rows) >= agreement]
    choices = choose_windows(candidates, use_interior=True)
    return [{**{key: row[key] for key in ("column", "start")},
             "real_count": int(sweep.mask[row["indices"]].sum())} for row in choices]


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
    actor = SourceViewSweep(args.output)
    try:
        result = runner.run_episode(actor, args.seed, env=env, diagnostic=actor)
    finally:
        env.close()
    if result.steps != 1 or actor.mask is None:
        raise ValueError("The single reset observation was not captured")
    with (args.output / "report.json").open("x") as stream:
        json.dump({
            "seed": args.seed, "task": args.task, "profile": args.profile, "views": actor.modified_views,
            "initial": measure(actor, ["initial"], agreement=1),
            "any_view": measure(actor, VIEW_OFFSETS_M, agreement=1),
            "repeated_view": measure(actor, VIEW_OFFSETS_M, agreement=2),
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
