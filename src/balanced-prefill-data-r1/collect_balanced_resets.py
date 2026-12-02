"""Collect one registered batch with persistent render workers and offline labels."""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import multiprocessing
import shutil
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from balanced_prefill_plan import validate_plan

BENCHMARK = None
ENVIRONMENT = None
CAMERAS = ("front", "left_wrist", "right_wrist")


def close_environment():
    global ENVIRONMENT
    if ENVIRONMENT is not None:
        ENVIRONMENT.close()
        ENVIRONMENT = None


class PublicResetCapture:
    action_mode = "cartesian_delta"
    requires_cameras = True

    def reset(self, context):
        self.finished, self.observation = False, None

    def act(self, observation, task=""):
        self.observation = {
            key: value.copy() for key, value in observation.items()
            if key in {*(f"observation.images.{c}" for c in CAMERAS),
                       "observation.state", "observation.eef_pose", "observation.force"}
        }
        self.finished = True
        action = np.zeros(14)
        action[[6, 13]] = 2 * np.asarray(observation["observation.state"])[[7, 15]] - 1
        return action


def collect_one(case, output):
    global BENCHMARK, ENVIRONMENT
    root = Path(output)
    if shutil.disk_usage(root).free < 20 * 2**30:
        raise RuntimeError("Data admission requires20GiB free")
    if ENVIRONMENT is None:
        BENCHMARK = make_cookie_benchmark(
            "variable-prefill", profile="basic", protocol="course-v1", max_steps=1)
        ENVIRONMENT = BENCHMARK.create_env(render_cameras=True)
        Finalize(None, close_environment, exitpriority=10)
    folder = root / "samples" / case["id"]
    folder.mkdir(parents=True, exist_ok=False)
    record = {**case, "group": f"quantity-{case['expected_count']}",
              "purpose": "Initial training image,not native success evaluation"}
    try:
        capture = PublicResetCapture()
        BENCHMARK.run_episode(capture, case["seed"], env=ENVIRONMENT)
        metadata = copy.deepcopy(BENCHMARK.last_attempt_metadata)
        scenario = metadata.get("scenario") or {}
        if (scenario.get("initial_target_counts") != [case["expected_count"]]
                or len(scenario.get("prefilled_slot_ids", [])) != case["expected_count"]):
            raise ValueError("Official reset retry changed the registered count stratum")
        observation = capture.observation
        if observation is None:
            raise ValueError("No public initial observation")
        images = {}
        for camera in CAMERAS:
            if shutil.disk_usage(root).free < 20 * 2**30:
                raise RuntimeError("Image admission requires20GiB free")
            image = np.asarray(observation[f"observation.images.{camera}"])
            path = folder / f"{camera}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError("Image write failed")
            images[camera] = {"path": str(path.relative_to(root)),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "shape": list(image.shape)}
        record.update(
            status="complete", images=images, reset_metadata=metadata,
            offline_labels={"capacity": 10},
            public_state={k: v.tolist() for k, v in observation.items()
                          if not k.startswith("observation.images.")})
    except (ValueError, RuntimeError, OSError) as error:
        record.update(status="reset_error", error_type=type(error).__name__, error=str(error))
    (folder / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    plan = json.loads((output / "plan.json").read_text())
    validate_plan(plan)
    episodes = output / "episodes.jsonl"
    if episodes.exists():
        raise FileExistsError("Preserve existing dataset receipts")
    rows = []
    written_bytes = sum(p.stat().st_size for p in output.iterdir() if p.is_file())

    def record(row):
        nonlocal written_bytes
        rows.append(row)
        line = json.dumps(row) + "\n"
        with episodes.open("a") as stream:
            stream.write(line)
        sample = output / "samples" / row["id"]
        written_bytes += len(line.encode()) + sum(
            p.stat().st_size for p in sample.iterdir() if p.is_file())
        errors = sum(r["status"] != "complete" for r in rows)
        summary = {
            "status": "complete" if len(rows) == plan["expected"] else "running",
            "received": len(rows), "expected": plan["expected"],
            "complete": len(rows) - errors, "reset_errors": errors,
            "native_evaluation_samples_added": 0,
        }
        temporary = output / "summary.pending"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(output / "summary.json")
        print(json.dumps({"received": len(rows), "expected": plan["expected"],
                          "case": row["id"], "status": row["status"]}), flush=True)
        if written_bytes > plan["maximum_dataset_bytes"]:
            raise RuntimeError("Dataset exceeded registered1GiB storage budget")

    try:
        if plan["workers"] == 1:
            for case in plan["cases"]:
                record(collect_one(case, str(output)))
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=plan["workers"], mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                jobs = [pool.submit(collect_one, case, str(output)) for case in plan["cases"]]
                for job in concurrent.futures.as_completed(jobs):
                    record(job.result())
    finally:
        close_environment()
    if any(r["status"] != "complete" for r in rows):
        raise RuntimeError("Dataset has reset errors;not admitted for training")


if __name__ == "__main__":
    main()
