"""Generate offline target-count training images with CPU software rendering."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from OpenGL import GL
from scipy.spatial.transform import Rotation

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark


class CollectionComplete(Exception):
    pass


class CounterfactualCollector:
    """Scene state and native labels are confined to this offline generator."""

    def __init__(self, environment, output, task, seed):
        self.environment = environment
        self.output = output
        self.task = task
        self.seed = seed
        self.rows = []
        self.renderer = None

    def reset(self, context):
        pass

    def act(self, observation, task=""):
        env = self.environment
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        half = np.asarray(env.config.cookie_transfer.cookie_half_size_m)
        floor = env.config.cookie_transfer.target_floor_z_m + .003
        initial = env.data.qpos.copy()
        target_center = env.data.xpos[env._target_bin_body].copy()
        target_rotation = env.data.xmat[env._target_bin_body].reshape(3, 3).copy()
        quaternion = Rotation.from_matrix(target_rotation).as_quat()
        self.renderer = mujoco.Renderer(
            env.model, height=env.config.image_height, width=env.config.image_width,
        )
        for count in range(len(slots) + 1):
            env.data.qpos[:] = initial
            env.data.qvel[:] = 0
            for index in range(count):
                body = env._cookie_bodies[index]
                joint = env.model.body_jntadr[body]
                address = env.model.jnt_qposadr[joint]
                local = np.r_[slots[index, :2], floor + half[2]]
                env.data.qpos[address:address + 3] = target_center + target_rotation @ local
                env.data.qpos[address + 3:address + 7] = np.r_[quaternion[3], quaternion[:3]]
            mujoco.mj_forward(env.model, env.data)
            actual = sum(env.privileged_cookie_in_target(i) for i in range(len(env._cookie_bodies)))
            if actual != count:
                raise ValueError(f"Counterfactual placement labels mismatch: requested{count}, actual{actual}")
            self.renderer.update_scene(env.data, camera="front")
            image = self.renderer.render()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe")):
                raise RuntimeError(f"CPU-only generator refuses hardware renderer: {renderer}")
            path = self.output / f"count-{count:02d}-front.jpg"
            Image.fromarray(image).save(path, quality=95)
            self.rows.append({
                "input": {"front_rgb": str(path.resolve())},
                "label_offline": {"native_valid_target_count": int(actual)},
                "metadata": {"task": self.task, "seed": self.seed, "renderer": renderer,
                             "scene": "Counterfactual poses, forward kinematics only"},
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        raise CollectionComplete()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=["2x5", "2x10"], default="2x10")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    benchmark = make_cookie_benchmark(args.task, profile="basic", protocol="course-v1", max_steps=1)
    env = benchmark.create_env(render_cameras=False)
    collector = CounterfactualCollector(env, args.output, args.task, args.seed)
    try:
        try:
            benchmark.run_episode(collector, args.seed, env=env)
        except CollectionComplete:
            pass
    finally:
        if collector.renderer is not None:
            collector.renderer.close()
        env.close()
    (args.output / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in collector.rows)
    )
    summary = {"frames": len(collector.rows), "native_pass_sample": False,
               "actor_executed": False, "GPU_used": False,
               "counts": [row["label_offline"]["native_valid_target_count"] for row in collector.rows],
               "limitations": "Single seed, clear stationary valid cookies; no occlusion/tilt augmentation"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
