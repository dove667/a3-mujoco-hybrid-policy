"""Locate the first predicted gripper-base contact along the public descent."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_public_placement_sweep import protected_columns
from run_frozen_cohort_episode import native_runner
from v10_leaves_17e0363838a9.two5_inner.observation_path import PathFeasibility


def base_contact_height(checker, observation, target, rotation, box, occupied):
    """Return the last safe waypoint height before the base intersects a column."""
    position = np.asarray(observation["observation.eef_pose"][:3])
    target = np.asarray(target)
    if target[2] >= position[2] or not occupied:
        return None
    # Use at most 1 mm of vertical travel per waypoint.
    count = int(np.ceil((position[2] - target[2]) / 0.001))
    waypoints = np.linspace(position, target, count + 1)
    path = [
        {"position": point, "rotation": rotation, "carrying": False}
        for point in waypoints[1:]
    ]
    result = checker.check_path(
        observation, path, None, {"target_box": box}, protected_objects=occupied,
    )
    occupied_names = {column["object_id"] for column in occupied}
    segments = [
        collision["segment"]
        for collision in result["conflicts"]
        if collision["piece"] == "L_2f85_base_collision"
        and collision["obstacle"] in occupied_names
    ]
    return float(waypoints[min(segments), 2]) if segments else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("visual", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    args = parser.parse_args()
    reference, visual, robot = [
        json.loads(path.read_text()) for path in (args.reference, args.visual, args.robot)
    ]
    case = reference["case"]
    seed = case["seed"]
    if not visual["exact_replay"] or robot["wrist_prefix_error_m"] > 1e-5 or not seed == visual["seed"] == robot["seed"]:
        parser.error("Expected exact public readouts for the same seed")
    frame = next(row for row in visual["recheck_frames"] if row["step"] == args.start)
    observation = next(row["observation"] for row in robot["samples"] if row["step"] == args.start)
    if frame["stage"] != "PLACE" or frame["frozen_place"] is None:
        parser.error("The start frame must have a frozen descent target")
    if not np.allclose(observation["observation.eef_pose"][:3], frame["wrist_m"], atol=1e-5, rtol=0):
        parser.error("Camera and robot readouts disagree on wrist position")

    occupied = protected_columns(frame["public_target_occupancy"])
    checker = PathFeasibility(native_runner(case).config)
    pose, rotation = frame["frozen_place"]
    contact = base_contact_height(checker, observation, pose, rotation, frame["frozen_box"], occupied)
    output = {
        "seed": seed, "public_start_step": args.start,
        "public_box_center_m": frame["frozen_box"]["center"],
        "observed_protected_columns": [obj["object_id"] for obj in occupied],
        "last_safe_base_height_m": contact,
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
