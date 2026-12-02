"""Compare held-object RGB fits across sealed alternate wrist views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from v10_leaves_17e0363838a9.two5_inner.perception import VisionEstimator


def fit_held_view(vision, observation, image, prior_center):
    wrist, wrist_rotation = vision._eef_rotation(observation)
    nominal = vision._robot_cameras(observation)["left_wrist"]
    camera = vision._v6_wrist_camera(nominal, observation)
    center = wrist + wrist_rotation @ prior_center
    half = vision.cookie_half.copy()
    half[1] = (0.0053616 + 0.085 * observation["observation.state"][7]) / 2
    # Keep the compression axis fixed and search the unobserved roll around it.
    squeeze = np.array([-1.0, 0.0, 0.0])
    fits = []
    for angle in np.linspace(0, np.pi, 6, endpoint=False):
        normal = np.array([0.0, np.sin(angle), np.cos(angle)])
        orientation = np.column_stack([np.cross(squeeze, normal), squeeze, normal])
        match = vision._v6_fit_colored_box(
            image, camera, center, wrist_rotation @ orientation, half, use_bevel=True,
        )
        if match is not None and 0.7 < match["area_ratio"] < 1.35:
            fits.append(match)
    if not fits:
        return {"accepted": False, "reason": "no_fit_with_plausible_area"}
    best = max(fits, key=lambda match: match["confidence"])
    return {
        "accepted": best["confidence"] >= 0.6,
        "confidence": best["confidence"], "iou": best["iou"], "residual_px": best["residual_px"],
        "center_tool": (wrist_rotation.T @ (best["center"] - wrist)).tolist(),
        "rotation_tool": (wrist_rotation.T @ best["rotation"]).tolist(),
    }


def fit_view(vision, frame, filename, prior_center):
    observation = {
        "observation.state": np.asarray(frame["public_state"]),
        "observation.eef_pose": np.asarray(frame["public_eef"]),
    }
    with Image.open(filename) as source:
        image = np.asarray(source.convert("RGB"))
    return {"step": frame["step"], **fit_held_view(vision, observation, image, prior_center)}


def main():
    from run_frozen_cohort_episode import native_runner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("public_readout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("view_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reference = json.loads(args.reference.read_text())
    readout = json.loads(args.public_readout.read_text())
    if not readout["exact_prefix"] or readout["seed"] != reference["case"]["seed"]:
        parser.error("The prior must come from a matching exact public readout")
    initial = next(frame["held"] for frame in readout["loaded_descent"] if frame["step"] == 327)
    prior_center = np.asarray(initial["center_tool"])
    vision = VisionEstimator(native_runner(reference["case"]).config)
    outputs = {}
    for folder in args.view_dirs:
        view_report = folder / "report.json"
        replay = json.loads((view_report if view_report.exists() else folder / "frames.json").read_text())
        prefix_error = replay.get("wrist_prefix_error_m", replay.get("wrist_max_error_m"))
        if prefix_error is None or prefix_error > 1e-5 or replay["seed"] != readout["seed"]:
            raise ValueError(f"Mismatched public replay: {folder}")
        matches = [
            fit_view(vision, frame, folder / frame["images"]["left_wrist"], prior_center)
            for frame in replay.get("observations", replay.get("frames"))
        ]
        accepted = [match["center_tool"] for match in matches if match["accepted"]]
        outputs[folder.name] = {
            "matches": matches, "accepted": len(accepted),
            "center_spread_mm": float(np.linalg.norm(np.ptp(accepted, axis=0)) * 1000) if accepted else None,
        }
    with args.output.open("x") as stream:
        json.dump(outputs, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
