"""Compare the planned and executed placement paths using public readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from run_frozen_cohort_episode import native_runner
from scipy.spatial.transform import Rotation
from v10_leaves_17e0363838a9.two5_inner.observation_path import PathFeasibility


def protected_columns(occupancy):
    objects = []
    for column, reading in (occupancy or {}).items():
        if reading.get("occluded") or float(reading.get("confidence") or 0) < 0.55:
            continue
        bounds = np.asarray(reading.get("bounds"), dtype=float)
        center = np.asarray(reading.get("box_center"), dtype=float)
        if (
            bounds.shape != (3, 2) or center.shape != (3,)
            or not np.isfinite(bounds).all() or not np.isfinite(center).all()
            or not np.all(bounds[:, 1] > bounds[:, 0])
        ):
            continue
        rotation = Rotation.from_euler("z", float(reading.get("box_yaw", 0.0))).as_matrix()
        objects.append({
            "object_id": f"observed_target_column_{column}", "box_key": "target_box", "frame": "world",
            "center_world": center + rotation @ bounds.mean(axis=1),
            "rotation_world": rotation, "half_size": np.diff(bounds, axis=1).ravel() / 2,
        })
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("visual_readout", type=Path)
    parser.add_argument("robot_readout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    visual = json.loads(args.visual_readout.read_text())
    robot = json.loads(args.robot_readout.read_text())
    case = reference["case"]
    if (
        case["task"] != "2x10" or not visual["exact_replay"] or robot["wrist_prefix_error_m"] > 1e-5
        or not case["seed"] == visual["seed"] == robot["seed"] or args.last <= args.start
    ):
        parser.error("Expected matching exact public observations from the recorded placement")

    frame_by_step = {frame["step"]: frame for frame in visual["recheck_frames"]}
    start = frame_by_step[args.start]
    if start["stage"] != "PLACE" or start["frozen_place"] is None:
        parser.error("Start from a recorded descent with a frozen public goal")
    observation = next(row["observation"] for row in robot["samples"] if row["step"] == args.start)
    if not np.allclose(observation["observation.eef_pose"][:3], start["wrist_m"], rtol=0, atol=1e-5):
        raise RuntimeError("Public camera and robot readouts disagree on wrist position")
    objects = protected_columns(start.get("public_target_occupancy"))
    pose, rotation = start["frozen_place"]
    actual = [
        {"name": f"recorded_{step}", "position": row["wrist_m"], "rotation": row["wrist_rotation"],
         "opening": row["opening"]}
        for step in range(args.start + 1, args.last + 1) if (row := frame_by_step.get(step)) is not None
    ]
    if len(actual) != args.last - args.start:
        parser.error("The executed path contains unsampled steps")
    box = start["frozen_box"]
    held = {"bounds_tool": start["held_bounds_tool"]} if start.get("held_bounds_tool") is not None else None
    checker = PathFeasibility(native_runner(case).config)
    scene = {"target_box": box, "path_scope": "loaded_target_observation"}
    output = {
        "seed": case["seed"], "start": args.start, "last": args.last,
        "observed_protected_columns": [obj["object_id"] for obj in objects],
    }
    if not objects or held is None or box is None:
        output["status"] = "insufficient_geometry"
    else:
        output["planned"] = checker.check_path(
            observation, [{"name": "frozen_landing", "position": pose, "rotation": rotation}],
            held, scene, protected_objects=objects,
        )
        output["executed"] = checker.check_path(observation, actual, held, scene, protected_objects=objects)

    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
