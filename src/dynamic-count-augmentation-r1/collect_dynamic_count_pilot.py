"""Render balanced partial targets at public robot poses for offline supervision."""

import json
import os
import shutil
from pathlib import Path

import cv2
import mujoco
import numpy as np
from a3_dual_arm_sim.contracts import LEFT_JOINTS, RIGHT_JOINTS
from a3_dual_arm_sim.tasks.cookie_scenarios import A3CookieScenarioEnv
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_public_process import read_preserved_bytes
from native_case_closure import digest
from OpenGL import GL
from prepare_joint_full100_pair import prior_seeds
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]


class Collected(Exception):
    pass


def public_pose_bank():
    corpus = json.loads((ROOT / "experiments/2026-11-28-progress-count-full100-r1/corpus.json").read_text())
    bank, cache = {}, {}
    for task in ["2x5", "2x10"]:
        for category in ["target", "source"]:
            for row in corpus["rows"]:
                metadata = row["metadata"]
                if (metadata["split"] != "train" or metadata["task"] != task
                        or metadata["domain"] != "native-retained"
                        or row["offline_labels"]["contained"][0] <= 0):
                    continue
                path = Path(row["public_inputs"]["front"]).parent / "public-frames.jsonl"
                if path not in cache:
                    cache[path] = {r["step"]: r for r in map(
                        json.loads, read_preserved_bytes(path).decode().splitlines())}
                frame = cache[path][metadata["frame_step"]]
                xyz = np.asarray(frame["observation.eef_pose"][:3])
                center = np.asarray([.095, .10] if category == "target" else [.17, .31])
                if np.linalg.norm(xyz[:2] - center) > .12 or not .77 < xyz[2] < 1:
                    continue
                bank[task, category] = {
                    "state": frame["observation.state"],
                    "eef_pose": frame["observation.eef_pose"],
                    "source_path": str(path), "source_sha256": digest(path),
                    "source_seed": metadata["seed"], "frame_step": metadata["frame_step"],
                    "source_split": "train",
                }
                break
            else:
                raise ValueError(f"No public training pose for {task}/{category}")
    return bank


def set_public_pose(env, record):
    state = np.asarray(record["state"], dtype=float)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected sixteen public joint/gripper values")
    for names, offset in [(LEFT_JOINTS, 0), (RIGHT_JOINTS, 8)]:
        for index, name in enumerate(names):
            env.data.qpos[env._qpos_ids[name]] = state[offset + index]
    for side, index in [("L", 7), ("R", 15)]:
        physical = (1 - np.clip(state[index], 0, 1)) * env.GRIPPER_RANGE_M
        for joint in env._finger_joints[side]:
            env.data.qpos[env.model.jnt_qposadr[joint]] = physical


def set_cookie(env, index, position, rotation):
    body = env._cookie_bodies[index]
    joint = env.model.body_jntadr[body]
    address = env.model.jnt_qposadr[joint]
    quaternion = Rotation.from_matrix(rotation).as_quat()
    env.data.qpos[address:address + 3] = position
    env.data.qpos[address + 3:address + 7] = np.r_[quaternion[3], quaternion[:3]]


class Collector:
    def __init__(self, env, output, task, seed, poses, stream):
        self.env, self.output, self.task, self.seed = env, output, task, seed
        self.poses, self.stream = poses, stream
        self.renderer = None
        self.rows = []

    def reset(self, context):
        pass

    def act(self, observation, task=""):
        env = self.env
        initial = env.data.qpos.copy()
        center = env.data.xpos[env._target_bin_body].copy()
        rotation = env.data.xmat[env._target_bin_body].reshape(3, 3).copy()
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        half_z = env.config.cookie_transfer.cookie_half_size_m[2]
        floor = env.config.cookie_transfer.target_floor_z_m + env.config.cookie_transfer.bin_wall_thickness_m / 2
        neutral = {"state": observation["observation.state"].tolist(),
                   "eef_pose": observation["observation.eef_pose"].tolist(),
                   "source_split": "generated-initial"}
        poses = {"neutral": neutral, **self.poses}
        rng = np.random.default_rng(self.seed)
        self.renderer = mujoco.Renderer(env.model, height=env.config.image_height,
                                        width=env.config.image_width)
        for count in range(len(slots) + 1):
            target_ids = rng.choice(len(env._cookie_bodies), count, replace=False)
            remaining = np.setdiff1d(np.arange(len(env._cookie_bodies)), target_ids)
            source_count = int(rng.integers(10, 61))
            source_ids = rng.choice(remaining, source_count, replace=False)
            active_ids = set(target_ids.tolist()) | set(source_ids.tolist())
            chosen_slots = rng.permutation(len(slots))[:count]
            for pose_name, pose in poses.items():
                if shutil.disk_usage("/data1").free < 20 * 1024**3:
                    raise RuntimeError("20GiB user floor reached")
                env.data.qpos[:] = initial
                env.data.qvel[:] = 0
                set_public_pose(env, pose)
                for index in range(len(env._cookie_bodies)):
                    if index not in active_ids:
                        set_cookie(env, index, [2 + .1 * index, -2, -1], np.eye(3))
                for index, slot in zip(target_ids, chosen_slots, strict=True):
                    local = np.r_[slots[slot], floor + half_z]
                    set_cookie(env, int(index), center + rotation @ local, rotation)
                mujoco.mj_forward(env.model, env.data)
                expected = np.asarray(pose["eef_pose"], dtype=float).reshape(2, 7)[:, :3]
                actual = env.data.site_xpos[list(env._eef_sites)]
                pose_error = float(np.max(np.linalg.norm(actual - expected, axis=-1)))
                if pose_error > .0005:
                    raise ValueError("Public joint pose did not reconstruct the recorded wrist positions")
                contained = sum(A3CookieScenarioEnv._inside_bin_region(env, i, env._target_bin_body)
                                for i in range(len(env._cookie_bodies)))
                source_presence = [bool(env._cookie_inside_source(i)) for i in range(len(env._cookie_bodies))]
                valid = sum(bool(env.privileged_cookie_in_target(i)) for i in range(len(env._cookie_bodies)))
                if contained != count or sum(source_presence) != source_count:
                    raise ValueError("Counterfactual geometric labels differ from requested layout")
                images = {}
                for camera in ["front", "left_wrist"]:
                    self.renderer.update_scene(env.data, camera=camera)
                    image = self.renderer.render()
                    renderer_name = GL.glGetString(GL.GL_RENDERER).decode()
                    if not any(name in renderer_name.lower() for name in ["llvmpipe", "softpipe"]):
                        raise RuntimeError("Offline collection must use CPU software renderer")
                    path = self.output / f"{self.task}-{count:02d}-{pose_name}-{camera}.jpg"
                    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    images[camera] = {"path": str(path), "sha256": digest(path)}
                row = {
                    "public_inputs": {key: value["path"] for key, value in images.items()},
                    "image_receipts": images,
                    "offline_labels": {"contained": [count, 0], "valid": [valid, 0],
                                       "present": [1, 0], "source_presence80": source_presence},
                    "metadata": {"task": self.task, "seed": self.seed, "split": "pilot_only",
                                 "pose": pose_name, "pose_provenance": pose,
                                 "source_count": source_count, "pose_fk_error_m": pose_error,
                                 "renderer": renderer_name, "domain": "forward-only-counterfactual"},
                }
                self.rows.append(row)
                self.stream.write(json.dumps(row) + "\n")
                self.stream.flush()
        raise Collected()


def main():
    if (os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1"
            or os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES") != "/usr/share/glvnd/egl_vendor.d/50_mesa.json"):
        raise RuntimeError("Use the verified CPU Mesa EGL environment")
    output = ROOT / "experiments/2026-11-29-dynamic-count-augmentation-pilot-r1"
    if output.exists():
        raise FileExistsError(output)
    bank = public_pose_bank()
    excluded = prior_seeds()
    rng = np.random.default_rng(2026112907)
    seeds = []
    while len(seeds) < 2:
        seed = int(rng.integers(1_000_000_000, 2_000_000_000))
        if seed not in excluded and seed not in seeds:
            seeds.append(seed)
    output.mkdir()
    plan = {"scope": "Bounded CPU prototype,all counts and three real public camera poses;not training/native evaluation",
            "cases": [{"task": task, "seed": seed} for task, seed in zip(["2x5", "2x10"], seeds, strict=True)],
            "minimum_free_gib": 20, "maximum_output_mib": 128,
            "labels_never_actor_inputs": True, "pose_sources": list(bank.values())}
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = []
    with (output / "samples.jsonl").open("w") as stream:
        for case in plan["cases"]:
            benchmark = make_cookie_benchmark(case["task"], profile="basic", protocol="course-v1", max_steps=1)
            env = benchmark.create_env(render_cameras=False)
            collector = Collector(env, output, case["task"], case["seed"],
                                  {name: bank[case["task"], name] for name in ["target", "source"]}, stream)
            try:
                try:
                    benchmark.run_episode(collector, case["seed"], env=env)
                except Collected:
                    rows.extend(collector.rows)
            finally:
                if collector.renderer is not None:
                    collector.renderer.close()
                env.close()
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if len(rows) != 96 or size > 128 * 1024**2:
        raise ValueError("Prototype population or storage ceiling changed")
    summary = {"status": "complete", "pairs": len(rows), "RGB_images": 2 * len(rows),
               "bytes": size, "counts": sorted({row["offline_labels"]["contained"][0] for row in rows}),
               "native_evaluation_samples_added": 0, "models_trained": 0, "GPU_used": False,
               "scope": "Two scenes,three public robot poses,shuffled partial targets,independent source inventory;pilot only",
               "runner_sha256": digest(Path(__file__))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
