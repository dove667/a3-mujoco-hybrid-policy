"""Collect targeted half-filled and rejection examples with disjoint initialization seeds."""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil

import mujoco
import numpy as np
from PIL import Image
from OpenGL import GL
from scipy.spatial.transform import Rotation

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from collect_counterfactual_images import CounterfactualCollector, CollectionComplete


class AugmentedCollector(CounterfactualCollector):
    def act(self, observation, task=""):
        env = self.environment
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        half = np.asarray(env.config.cookie_transfer.cookie_half_size_m)
        floor = env.config.cookie_transfer.target_floor_z_m + .003
        initial = env.data.qpos.copy()
        center = env.data.xpos[env._target_bin_body].copy()
        initial_rotation = env.data.xmat[env._target_bin_body].reshape(3, 3).copy()
        target_joint = env.model.body_jntadr[env._target_bin_body]
        target_address = env.model.jnt_qposadr[target_joint]
        rng = np.random.default_rng(self.seed + 71329)
        self.renderer = mujoco.Renderer(env.model, height=env.config.image_height,
                                        width=env.config.image_width)
        left = np.lexsort((slots[:, 1], slots[:, 0]))
        right = np.lexsort((slots[:, 1], -slots[:, 0]))
        cases = [("empty", 0, left), ("left", 5, left), ("right", 5, right),
                 ("partial", 3, left), ("full", len(slots), left),
                 ("rotated_left", 5, left), ("rotated_right", 5, right)]
        for mode, count, order in cases:
            env.data.qpos[:] = initial
            env.data.qvel[:] = 0
            yaw = float(rng.uniform(-10, 10))
            if mode.startswith("rotated"):
                yaw = float(rng.choice([-1, 1]) * rng.uniform(30, 80))
            elif mode == "empty":
                yaw = float(rng.uniform(-90, 90))
            rotation = initial_rotation @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            quat = Rotation.from_matrix(rotation).as_quat()
            env.data.qpos[target_address + 3:target_address + 7] = np.r_[quat[3], quat[:3]]
            cookies = rng.permutation(len(env._cookie_bodies))
            for number in range(count):
                body = env._cookie_bodies[cookies[number]]
                address = env.model.jnt_qposadr[env.model.body_jntadr[body]]
                local = np.r_[slots[order[number], :2], floor + half[2]]
                env.data.qpos[address:address + 3] = center + rotation @ local
                env.data.qpos[address + 3:address + 7] = np.r_[quat[3], quat[:3]]
            mujoco.mj_forward(env.model, env.data)
            actual = sum(env.privileged_cookie_in_target(i) for i in range(len(env._cookie_bodies)))
            if actual != count:
                raise ValueError(f"Requested{count}, native{actual}")
            label = 0 if count == 0 else (
                1 if mode == "left" and len(slots) == 10 else
                2 if mode == "right" and len(slots) == 10 else 3)
            self.renderer.update_scene(env.data, camera="front")
            image = self.renderer.render()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe")):
                raise RuntimeError("Require CPU software renderer")
            path = self.output / f"{mode}-front.jpg"
            Image.fromarray(image).save(path, quality=95)
            self.rows.append({
                "input": {"front_rgb": str(path.resolve())},
                "label_offline": {"native_valid_target_count": int(actual),
                                  "occupied_class": label},
                "metadata": {"task": self.task, "seed": self.seed, "layout": mode,
                             "target_yaw_delta_rad": float(np.deg2rad(yaw)),
                             "requested_valid": count, "tilted_extras": 0,
                             "capacity": len(slots), "renderer": renderer,
                             "scene": "Offline occupancy supervision; no actor execution"},
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        raise CollectionComplete()


def collect(job):
    output = Path(job["output"])
    if shutil.disk_usage("/data1").free < 52 * 1024**3:
        return {**job, "status": "deferred_disk_floor", "frames": 0}
    output.mkdir(exist_ok=False)
    benchmark = make_cookie_benchmark(job["task"], profile=job["profile"],
                                      protocol="course-v1", max_steps=1)
    env = benchmark.create_env(render_cameras=False)
    collector = AugmentedCollector(env, output, job["task"], job["seed"])
    try:
        try:
            benchmark.run_episode(collector, job["seed"], env=env)
        except CollectionComplete:
            pass
    finally:
        if collector.renderer is not None:
            collector.renderer.close()
        env.close()
    for row in collector.rows:
        row["metadata"].update(split=job["split"], context=job["id"], profile=job["profile"])
    (output / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in collector.rows))
    return {**job, "status": "complete", "frames": len(collector.rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-seeds", type=int, default=24)
    parser.add_argument("--validation-seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for split, number, start in [("train", args.train_seeds, 530100100),
                                  ("validation", args.validation_seeds, 540100100)]:
        for task in ["2x5", "2x10"]:
            for index in range(number):
                profile = ["basic", "medium", "advanced"][index % 3]
                identity = f"{split}-{task}-{profile}-{start + index}"
                jobs.append({"id": identity, "task": task, "profile": profile,
                             "seed": start + index, "split": split,
                             "output": str((args.output / identity).resolve())})
    (args.output / "plan.json").write_text(json.dumps({
        "purpose": "Balanced target-count supervision; labels only, no actor execution",
        "workers": args.workers, "jobs": jobs,
        "native_pass_samples": False, "GPU_used": False,
    }, indent=2) + "\n")
    results = []
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(collect, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {**job, "status": "failed", "error": repr(error), "frames": 0}
            results.append(result)
            (args.output / "progress.json").write_text(json.dumps({
                "expected": len(jobs), "received": len(results), "results": results,
            }, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    rows = []
    for result in results:
        if result["status"] == "complete":
            rows.extend(json.loads(line) for line in
                        (Path(result["output"]) / "samples.jsonl").read_text().splitlines())
    (args.output / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = {
        "status": "complete" if all(row["status"] == "complete" for row in results) else "incomplete",
        "jobs": len(jobs), "frames": len(rows), "native_pass_samples": False, "GPU_used": False,
        "split_counts": dict(collections.Counter(row["metadata"]["split"] for row in rows)),
        "invalid_pose_images": sum(row["metadata"]["tilted_extras"] > 0 for row in rows),
        "counts": dict(sorted(collections.Counter(
            row["label_offline"]["native_valid_target_count"] for row in rows).items())),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if summary["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
