"""Add nearby outside-box packets to offline target-count training scenes."""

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
        rng = np.random.default_rng(self.seed + 82317)
        self.renderer = mujoco.Renderer(env.model, height=env.config.image_height,
                                        width=env.config.image_width)
        orders = {
            "column": np.lexsort((slots[:, 1], slots[:, 0])),
            "reverse_column": np.lexsort((slots[:, 1], -slots[:, 0])),
            "row": np.lexsort((slots[:, 0], slots[:, 1])),
            "scattered": rng.permutation(len(slots)),
        }

        def place(index, slot, rotation, body_rotation):
            body = env._cookie_bodies[index]
            joint = env.model.body_jntadr[body]
            address = env.model.jnt_qposadr[joint]
            local = np.r_[slot[:2], floor + half[2]]
            quaternion = Rotation.from_matrix(body_rotation).as_quat()
            env.data.qpos[address:address + 3] = center + rotation @ local
            env.data.qpos[address + 3:address + 7] = np.r_[quaternion[3], quaternion[:3]]

        for mode, order in orders.items():
            yaw = 0.0 if mode == "column" else float(rng.uniform(-np.pi / 2, np.pi / 2))
            rotation = initial_rotation @ Rotation.from_euler("z", yaw).as_matrix()
            quaternion = Rotation.from_matrix(rotation).as_quat()
            cookies = rng.permutation(len(env._cookie_bodies))
            for count in range(len(slots) + 1):
                env.data.qpos[:] = initial
                env.data.qvel[:] = 0
                env.data.qpos[target_address + 3:target_address + 7] = np.r_[quaternion[3], quaternion[:3]]
                for number in range(count):
                    place(cookies[number], slots[order[number]], rotation, rotation)
                extras = 0
                if count < len(slots) and rng.random() < .5:
                    extras = int(rng.integers(1, min(3, len(slots) - count) + 1))
                    for number in range(count, count + extras):
                        axis = "x" if rng.random() < .5 else "y"
                        angle = float(rng.uniform(35, 80) * rng.choice([-1, 1]))
                        tilted = rotation @ Rotation.from_euler(axis, angle, degrees=True).as_matrix()
                        place(cookies[number], slots[order[number]], rotation, tilted)
                # A separate random stream preserves the original valid layouts.
                outside = []
                negative_rng = np.random.default_rng(self.seed + 928311 + count * 31
                                                     + list(orders).index(mode) * 10007)
                if self.enable_outside and negative_rng.random() < .5:
                    available = len(cookies) - count - extras
                    number_outside = int(negative_rng.integers(1, min(5, available) + 1))
                    axis = int(negative_rng.integers(0, 2))
                    tangent = 1 - axis
                    sign = int(negative_rng.choice([-1, 1]))
                    box_half = np.asarray(env.config.cookie_transfer.target_bin_half_size_m)
                    angle = float(negative_rng.uniform(-40, 40))
                    lean = Rotation.from_euler("y" if axis == 0 else "x",
                                               angle, degrees=True).as_matrix()
                    extent = np.abs(lean) @ half
                    for packet_index in range(number_outside):
                        index = int(cookies[count + extras + packet_index])
                        local = np.zeros(3)
                        local[axis] = sign * (box_half[axis] + extent[axis]
                                              + float(negative_rng.uniform(.001, .008)))
                        local[tangent] = ((packet_index - (number_outside - 1) / 2)
                                          * (2 * extent[tangent] + .001))
                        local[2] = floor + extent[2]
                        body = env._cookie_bodies[index]
                        address = env.model.jnt_qposadr[env.model.body_jntadr[body]]
                        quaternion_outside = Rotation.from_matrix(rotation @ lean).as_quat()
                        env.data.qpos[address:address + 3] = center + rotation @ local
                        env.data.qpos[address + 3:address + 7] = np.r_[
                            quaternion_outside[3], quaternion_outside[:3]]
                        outside.append(index)
                mujoco.mj_forward(env.model, env.data)
                if any(env.privileged_cookie_in_target(i) for i in outside):
                    raise ValueError("An outside negative unexpectedly satisfies native count")
                actual = sum(env.privileged_cookie_in_target(i) for i in range(len(env._cookie_bodies)))
                if not count <= actual <= len(slots):
                    raise ValueError(f"Invalid count geometry: requested{count}, native{actual}")
                self.renderer.update_scene(env.data, camera="front")
                image = self.renderer.render()
                renderer = GL.glGetString(GL.GL_RENDERER).decode()
                if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe")):
                    raise RuntimeError("Offline generator requires CPU software renderer")
                path = self.output / f"{mode}-{count:02d}-front.jpg"
                Image.fromarray(image).save(path, quality=95)
                self.rows.append({
                    "input": {"front_rgb": str(path.resolve())},
                    "label_offline": {"native_valid_target_count": int(actual)},
                    "metadata": {"task": self.task, "seed": self.seed, "layout": mode,
                                 "target_yaw_delta_rad": yaw, "requested_valid": count,
                                 "tilted_extras": extras, "capacity": len(slots),
                                 "outside_packet_size": len(outside),
                                 "renderer": renderer, "scene": "Offline forward-only counterfactual"},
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
    collector.enable_outside = job["split"] == "train"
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
    parser.add_argument("--train-seeds", type=int, default=16)
    parser.add_argument("--validation-seeds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for split, number, start in [("train", args.train_seeds, 510100100),
                                  ("validation", args.validation_seeds, 520100100)]:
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
        "outside_packet_images": sum(row["metadata"]["outside_packet_size"] > 0 for row in rows),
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
