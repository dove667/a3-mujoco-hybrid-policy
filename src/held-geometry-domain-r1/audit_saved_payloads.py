"""Measure held-pose error on exact replay labels and saved public JPEG frames."""

import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from held_pose_data import PUBLIC_SHAPES, public_features
from held_pose_model import decode_pose
from reference_held_pose_model import ReferenceHeldPoseModel, ARCHITECTURE
from reference_neural_held_pose import NeuralHeldPose, PublicGraspReference
from run_episode_cases import write_json


def summarize(rows, correction=None):
    if not rows:
        return {"samples": 0}
    predicted = np.asarray([row["prediction_center_tool"] for row in rows])
    actual = np.asarray([row["labels_offline"]["center_tool"] for row in rows])
    delta = actual - predicted
    error = np.linalg.norm(delta, axis=1) * 1000
    result = {
        "samples": len(rows), "median_center_mm": float(np.median(error)),
        "p90_center_mm": float(np.quantile(error, 0.9)),
        "mean_residual_tool_mm": (delta.mean(0) * 1000).tolist(),
        "mean_rotation_error_deg": float(np.mean([r["rotation_error_deg"] for r in rows])),
    }
    if correction is not None:
        corrected = np.linalg.norm(delta - correction, axis=1) * 1000
        result["train_bias_corrected_median_mm"] = float(np.median(corrected))
        result["train_bias_corrected_p90_mm"] = float(np.quantile(corrected, 0.9))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if (args.study / "audit-summary.json").exists():
        parser.error("Audit already sealed; choose a new study for a changed analysis")
    collection = json.loads((args.study / "summary.json").read_text())
    if collection["status"] != "complete" or any(r["returncode"] for r in collection["results"]):
        parser.error("All exact replays must finish successfully before analysis")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != ARCHITECTURE or checkpoint["feature_contract"] != "public56-v1":
        raise ValueError("Unexpected legacy feature or architecture contract")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = ReferenceHeldPoseModel(checkpoint["mode"]).eval()
    model.load_state_dict(checkpoint["weights"])
    all_rows = []
    plan = json.loads((args.study / "plan.json").read_text())
    for case in plan["cases"]:
        source = Path(case["source"])
        replay = json.loads((args.study / case["id"] / "summary.json").read_text())
        if replay["max_wrist_error"] > 2e-6 or replay["max_force_error"] > 2e-4:
            raise ValueError("Physical replay diverged")
        geometry = np.load(args.study / case["id"] / "world-geometry.npz")
        action_lines = (source / "frames/executed-actions.jsonl").read_text().splitlines(keepends=True)
        prefix_sha = hashlib.sha256("".join(action_lines[:replay["steps"]]).encode()).hexdigest()
        if prefix_sha != replay["sealed_prefix_sha256"]:
            raise ValueError("Action prefix changed after label replay")
        actions = [json.loads(line) for line in action_lines]
        frames = {r["step"]: r for r in map(json.loads, (source / "frames/public-frames.jsonl").read_text().splitlines())}
        reference = PublicGraspReference()
        prediction_parity_checked = False
        for step in range(replay["steps"]):
            public = {
                "observation.state": geometry["public_state"][step],
                "observation.eef_pose": np.asarray(actions[step]["eef_pose_public"]),
                "observation.force": np.asarray(actions[step]["force_public"]),
            }
            reference.before_action(public)
            phase = actions[step]["executed_phase"]
            ids = replay["timeline"][step]["high_center_near_wrist_ids"]
            pads = public["observation.force"][12:14]
            eligible = (
                step in frames and len(ids) == 5 and reference.eef is not None
                and phase in {"LIFT", "TRANSPORT", "PLACE"}
                and 1.0 <= min(pads) <= max(pads) <= 2.2
                and abs(pads[0] - pads[1]) <= 0.25
            )
            if eligible:
                frame = frames[step]
                for key in PUBLIC_SHAPES:
                    tolerance = 2e-4 if key == "observation.force" else 2e-5
                    if not np.allclose(public[key], frame[key], atol=tolerance, rtol=0):
                        raise ValueError("Saved public frame differs from physical replay")
                # Model inputs come from the original recording, independent of replay labels.
                public = {key: np.asarray(frame[key]) for key in PUBLIC_SHAPES}
                pose = public["observation.eef_pose"][:7]
                tool = Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()
                world_center = geometry["cookie_xyz"][step, ids].mean(0)
                rotations = geometry["cookie_rotation"][step, ids].astype(float)
                world_rotation = Rotation.from_matrix(rotations).mean().as_matrix()
                spread = Rotation.from_matrix(world_rotation.T @ rotations).magnitude()
                center = tool.T @ (world_center - pose[:3])
                rotation = tool.T @ world_rotation
                if np.rad2deg(spread).max() <= 10 and np.linalg.norm(center) <= 0.1:
                    if not np.allclose(tool @ center + pose[:3], world_center, atol=1e-7):
                        raise ValueError("Tool/world transform failed round trip")
                    input_row = {
                        "public": public,
                        "derived_public": {"grasp_reference_eef": reference.eef.copy()},
                    }
                    features = torch.from_numpy(public_features(input_row))[None]
                    paths = [source / "frames" / frame["images"][camera]
                             for camera in ("front", "left_wrist")]
                    rgb = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                           for path in paths]
                    images = torch.cat([
                        torch.from_numpy(cv2.resize(image, (128,128))).permute(2,0,1)
                        for image in rgb
                    ])[None].float() / 255
                    with torch.inference_mode():
                        predicted_center, predicted_rotation = decode_pose(model(features, images))
                    pc = predicted_center[0].numpy()
                    pr = predicted_rotation[0].numpy()
                    if not prediction_parity_checked:
                        runtime = object.__new__(NeuralHeldPose)
                        runtime.model, runtime.reference = model, reference
                        observed = {
                            **public, "observation.images.front": rgb[0],
                            "observation.images.left_wrist": rgb[1],
                        }
                        runtime_value = runtime.predict(observed)
                        if runtime_value is not None:
                            np.testing.assert_allclose(runtime_value[0], pc, atol=1e-7, rtol=0)
                            np.testing.assert_allclose(runtime_value[1], pr, atol=1e-7, rtol=0)
                            prediction_parity_checked = True
                    all_rows.append({
                        "case": case["id"], "source": case["source"], "step": step,
                        "split": case["split"], "seed": case["seed"], "phase": phase,
                        "public": {key: value.tolist() for key, value in public.items()},
                        "derived_public": {"grasp_reference_eef": reference.eef.tolist()},
                        "images": [str(path) for path in paths],
                        "image_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
                        "labels_offline": {"indices": ids, "count": 5,
                                           "center_tool": center.tolist(),
                                           "rotation_tool": rotation.tolist()},
                        "prediction_center_tool": pc.tolist(),
                        "rotation_error_deg": float(np.rad2deg(
                            Rotation.from_matrix(pr.T @ rotation).magnitude())),
                    })
            reference.after_action_selection(public, phase)
    train = [r for r in all_rows if r["split"] == "audit_train"]
    if not train:
        raise ValueError("No usable training-side calibration samples")
    context_means = [
        np.mean([
            np.asarray(r["labels_offline"]["center_tool"]) - np.asarray(r["prediction_center_tool"])
            for r in train if r["case"] == case
        ], axis=0)
        for case in sorted({r["case"] for r in train})
    ]
    correction = np.mean(context_means, axis=0)
    result = {
        "scope": "Offline held-pose domain audit;no model replacement or native pass sample",
        "image_limitation": "Saved JPEGs rather than original lossless RGB;full runtime eligibility not reconstructed",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "train_only_mean_residual_m": correction.tolist(),
        "estimator": "Equal weight per training context;validation seed excluded from fit",
        "by_case": {c["id"]: summarize([r for r in all_rows if r["case"] == c["id"]], correction)
                    for c in plan["cases"]},
        "by_split": {split: summarize([r for r in all_rows if r["split"] == split], correction)
                     for split in ("audit_train", "audit_validation")},
    }
    with (args.study / "samples.jsonl").open("x") as stream:
        for row in all_rows:
            stream.write(json.dumps(row) + "\n")
    write_json(args.study / "audit-summary.json", result)
    print(json.dumps(result["by_split"], indent=2))


if __name__ == "__main__":
    main()
