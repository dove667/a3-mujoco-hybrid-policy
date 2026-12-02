"""Measure estimated cookie-group clearance against the public target-box pose."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark


def projected_box(position, wrist_rotation, group_center, group_rotation, half_size, box):
    yaw = float(box["yaw"])
    axis_x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    axis_y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    axes = np.stack((axis_x, axis_y, [0.0, 0.0, 1.0]))
    group_pose = np.asarray(wrist_rotation) @ group_rotation
    relative_center = np.asarray(position) + np.asarray(wrist_rotation) @ group_center - box["center"]
    local_center = axes @ relative_center
    radius = np.abs(axes @ group_pose) @ half_size
    return local_center - radius, local_center + radius


def assess_frame(frame, geometry):
    held = frame.get("held") or {}
    box = frame.get("frozen_box") or {}
    confidence = float(held.get("pose_confidence") or 0)
    count = held.get("count")
    if (
        confidence < 0.6 or count != 5 or not box.get("center") or box.get("occluded")
        or held.get("center_tool") is None or held.get("rotation_tool") is None
    ):
        return {"step": frame["step"], "valid": False, "confidence": confidence}
    half_size = np.asarray(geometry.cookie_half_size_m).copy()
    half_size[1] *= count
    group_center = np.asarray(held["center_tool"])
    group_rotation = np.asarray(held["rotation_tool"])
    box_half = float(geometry.target_bin_half_size_m[0] - geometry.bin_wall_thickness_m)
    bottom, top = projected_box(frame["wrist_m"], frame["wrist_rotation"], group_center, group_rotation, half_size, box)

    def margins(lower, upper):
        return {
            "left_margin_mm": float(1000 * (lower[0] + box_half)),
            "right_margin_mm": float(1000 * (box_half - upper[0])),
            "bottom_mm": float(lower[2] * 1000),
        }

    result = {"step": frame["step"], "valid": True, "confidence": confidence, "observed": margins(bottom, top)}
    if frame.get("goal") is not None:
        position, rotation = frame["goal"]
        bottom, top = projected_box(position, rotation, group_center, group_rotation, half_size, box)
        result["planned"] = margins(bottom, top)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("readout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    observations = json.loads(args.readout.read_text())
    case = reference["case"]
    if case["task"] != "2x5" or observations["seed"] != case["seed"] or not observations["exact_prefix"]:
        parser.error("Expected an exact public readout for the reference episode")
    runner = make_cookie_benchmark(
        case["task"], profile=case["profile"], source_column=str(case["source_column"]),
        prompt_style=case["prompt_style"], max_steps=case["max_steps"],
    )
    geometry = runner.config.cookie_transfer
    assessment = [
        assess_frame(frame, geometry)
        for frame in observations["loaded_descent"] if frame["stage"] == "PLACE"
    ]
    with args.output.open("x") as stream:
        json.dump({"seed": case["seed"], "samples": assessment}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
