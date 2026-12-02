"""Validate frozen center calibration on new exact video replay labels and original RGB."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from held_pose_data import PUBLIC_SHAPES, public_features
from held_pose_model import decode_pose
from reference_held_pose_model import ReferenceHeldPoseModel
from reference_neural_held_pose import PublicGraspReference
from train_calibration import summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    calibration = json.loads(args.calibration.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = ReferenceHeldPoseModel(checkpoint["mode"]).eval()
    model.load_state_dict(checkpoint["weights"])
    samples, evidence = [], []
    for directory in sorted(args.replays.iterdir()):
        if not (directory / "summary.json").exists():
            continue
        replay = json.loads((directory / "summary.json").read_text())
        if replay.get("status") != "complete":
            continue
        if replay["max_eef_error"] != 0 or replay["max_force_error"] != 0:
            raise ValueError("Require exact replay labels")
        source = Path(replay["source"])
        actions = [json.loads(row) for row in
                   (source / "frames/executed-actions.jsonl").read_text().splitlines()]
        frames = {row["step"]: row for row in map(json.loads,
                  (source / "frames/public-frames.jsonl").read_text().splitlines())}
        trace = directory / "video/trace.jsonl.gz"
        reference = PublicGraspReference()
        previous_after = None
        with gzip.open(trace, "rt") as stream:
            for line in stream:
                event = json.loads(line)
                step = event["step"]
                phase = actions[step]["executed_phase"]
                public = {key: np.asarray(event["observation_before"][key])
                          for key in PUBLIC_SHAPES}
                reference.before_action(public)
                eligible = (previous_after is not None and step in frames
                            and phase in {"LIFT", "TRANSPORT"} and reference.eef is not None
                            and 1. <= min(public["observation.force"][12:14])
                            <= max(public["observation.force"][12:14]) <= 2.2
                            and abs(np.diff(public["observation.force"][12:14])[0]) <= .25)
                if eligible:
                    xyz = np.asarray(previous_after["cookie_positions"])
                    ordered = np.argsort(-xyz[:, 2])
                    ids = ordered[:5]
                    separated = (xyz[ordered[4], 2] - xyz[ordered[5], 2] > .005
                                 and np.max(np.linalg.norm(
                                     xyz[ids] - public["observation.eef_pose"][:3], axis=1)) < .11)
                    if separated:
                        frame = frames[step]
                        for key in PUBLIC_SHAPES:
                            np.testing.assert_allclose(public[key], frame[key], atol=2e-5, rtol=0)
                        # Inputs use original camera files and saved public state only.
                        public = {key: np.asarray(frame[key]) for key in PUBLIC_SHAPES}
                        row = {"case": directory.name, "step": step, "split": "cold_validation",
                               "public": {key: value.tolist() for key, value in public.items()},
                               "derived_public": {"grasp_reference_eef": reference.eef.tolist()}}
                        pose = public["observation.eef_pose"][:7]
                        tool = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                        quat = np.asarray(previous_after["cookie_quaternions"])[ids]
                        rotations = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
                        mean_rotation = rotations.mean().as_matrix()
                        spread = np.rad2deg(Rotation.from_matrix(
                            mean_rotation.T @ rotations.as_matrix()).magnitude()).max()
                        center = tool.T @ (xyz[ids].mean(0) - pose[:3])
                        if spread <= 10 and np.linalg.norm(center) <= .1:
                            paths = [source / "frames" / frame["images"][camera]
                                     for camera in ("front", "left_wrist")]
                            rgb = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                                   for path in paths]
                            images = torch.cat([torch.from_numpy(cv2.resize(image, (128, 128)))
                                                .permute(2, 0, 1) for image in rgb])[None].float() / 255
                            with torch.inference_mode():
                                predicted, rotation = decode_pose(
                                    model(torch.from_numpy(public_features(row))[None], images))
                            row.update(prediction_center_tool=predicted[0].numpy().tolist(),
                                       images=[str(path) for path in paths],
                                       labels_offline={"center_tool": center.tolist(),
                                                       "rotation_tool": (tool.T @ mean_rotation).tolist(),
                                                       "count": 5, "indices": ids.tolist()})
                            samples.append(row)
                reference.after_action_selection(public, phase)
                previous_after = event["after"]
        evidence.append({"case": directory.name, "source": str(source),
                         "replay_trace_sha256": digest(trace)})
    if not samples:
        raise ValueError("No independently separated five-cookie free-flight samples")
    cases = {}
    for name in sorted({row["case"] for row in samples}):
        selected = [row for row in samples if row["case"] == name]
        cases[name] = {"baseline": summarize(selected), "calibrated": summarize(selected, calibration)}
    report = {
        "status": "complete", "scope": "New-context offline validation; no retraining or policy integration",
        "eligibility": "LIFT/TRANSPORT, five elevated separated cookies, public bilateral stable force",
        "sample_count": len(samples), "case_count": len(cases),
        "baseline": summarize(samples), "calibrated": summarize(samples, calibration), "by_case": cases,
        "calibration_sha256": digest(args.calibration), "RGB_model_sha256": digest(args.checkpoint),
        "sources": evidence,
    }
    (args.output / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ["status", "sample_count", "case_count", "baseline", "calibrated"]}), flush=True)


if __name__ == "__main__":
    main()
