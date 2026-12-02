"""Extract public-input pose supervision from complete native grouped rollouts."""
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
from reference_held_pose_model import ARCHITECTURE, ReferenceHeldPoseModel
from reference_neural_held_pose import PublicGraspReference


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_text(path):
    if path.exists():
        return path.read_text()
    with gzip.open(path.with_name(path.name + ".gz"), "rt") as stream:
        return stream.read()


def extract_episode(folder, case, model, split):
    actions = [json.loads(line) for line in read_text(
        folder / "frames/executed-actions.jsonl").splitlines()]
    frames = {row["step"]: row for row in map(json.loads,
              (folder / "frames/public-frames.jsonl").read_text().splitlines())}
    with gzip.open(folder / "process/process.jsonl.gz", "rt") as stream:
        geometry = {row["native_step"] + 1: row["geometry_offline_after_step"]
                    for row in map(json.loads, stream)
                    if row["event"] == "step" and "geometry_offline_after_step" in row}
    native = json.loads((folder / "native-report.json").read_text())["episodes"][0]
    if len(actions) != native["steps"]:
        raise ValueError("Incomplete original native actions")
    reference = PublicGraspReference()
    samples = []
    for step, action in enumerate(actions):
        partial = {"observation.eef_pose": np.asarray(action["eef_pose_public"]),
                   "observation.force": np.asarray(action["force_public"])}
        phase = action["executed_phase"]
        reference.before_action(partial)
        pads = partial["observation.force"][12:14]
        eligible = (step in geometry and step in frames and reference.eef is not None
                    and phase in {"LIFT", "TRANSPORT"}
                    and 1. <= min(pads) <= max(pads) <= 2.2 and abs(pads[0] - pads[1]) <= .25)
        if eligible:
            xyz = np.asarray(geometry[step]["cookie_xyz"])
            ordered = np.argsort(-xyz[:, 2])
            ids = ordered[:5]
            separated = (len(ordered) > 5 and xyz[ordered[4], 2] - xyz[ordered[5], 2] > .005
                         and np.max(np.linalg.norm(
                             xyz[ids] - partial["observation.eef_pose"][:3], axis=1)) < .11)
            if separated:
                frame = frames[step]
                for key, tolerance in [("observation.eef_pose", 2e-5), ("observation.force", 2e-4)]:
                    np.testing.assert_allclose(frame[key], partial[key], atol=tolerance, rtol=0)
                public = {key: np.asarray(frame[key]) for key in PUBLIC_SHAPES}
                pose = public["observation.eef_pose"][:7]
                tool = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                quat = np.asarray(geometry[step]["cookie_quaternion_wxyz"])[ids]
                rotations = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
                mean = rotations.mean().as_matrix()
                spread = np.rad2deg(Rotation.from_matrix(mean.T @ rotations.as_matrix()).magnitude()).max()
                center = tool.T @ (xyz[ids].mean(0) - pose[:3])
                if spread <= 10 and np.linalg.norm(center) <= .1:
                    row = {"case": "grouped/" + case["training_group"], "episode_id": case["id"],
                           "source": str(folder), "step": step, "seed": case["seed"], "split": split,
                           "phase": phase, "public": {key: value.tolist() for key, value in public.items()},
                           "derived_public": {"grasp_reference_eef": reference.eef.tolist()},
                           "labels_offline": {"indices": ids.tolist(), "count": 5,
                                             "center_tool": center.tolist(),
                                             "rotation_tool": (tool.T @ mean).tolist()}}
                    paths = [folder / "frames" / frame["images"][camera]
                             for camera in ("front", "left_wrist")]
                    rgb = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in paths]
                    images = torch.cat([torch.from_numpy(cv2.resize(image, (128, 128)))
                                        .permute(2, 0, 1) for image in rgb])[None].float() / 255
                    with torch.inference_mode():
                        predicted, _ = decode_pose(
                            model(torch.from_numpy(public_features(row))[None], images))
                    row.update(prediction_center_tool=predicted[0].numpy().tolist(),
                               images=[str(path) for path in paths],
                               image_sha256=[digest(path) for path in paths])
                    samples.append(row)
        reference.after_action_selection(partial, phase)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    config = json.loads((args.study / "config.json").read_text())
    if (args.study / "samples.jsonl").exists():
        raise FileExistsError("Preserve previous supervised data")
    train_groups = set(config["training_group_indices"])
    validation_groups = set(config["validation_group_indices"])
    if train_groups & validation_groups or train_groups | validation_groups != set(range(12)):
        raise ValueError("Declare a disjoint complete split of the12 native initial contexts")
    collection = Path(config["collection"])
    summary = json.loads((collection / "summary.json").read_text())
    if summary["status"] != "complete" or summary["native_completed"] != 48:
        raise ValueError("Require all48 native training-data episodes")
    if (collection / "status").read_text().strip() != "0":
        raise ValueError("Collection source/model closure has not finished")
    if digest(collection / "plan.json") != config["collection_plan_sha256"]:
        raise ValueError("Declared collection plan changed")
    checkpoint_path = Path(config["RGB_checkpoint"])
    if digest(checkpoint_path) != config["RGB_checkpoint_sha256"]:
        raise ValueError("Frozen RGB model changed")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != ARCHITECTURE or checkpoint["feature_contract"] != "public56-v1":
        raise ValueError("Unexpected RGB model contract")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = ReferenceHeldPoseModel(checkpoint["mode"]).eval()
    model.load_state_dict(checkpoint["weights"])
    old = Path(config["old_samples"])
    if digest(old) != config["old_samples_sha256"]:
        raise ValueError("Old training examples changed")
    samples = [row for row in map(json.loads, old.read_text().splitlines())
               if row["split"] == "audit_train"]
    plan = json.loads((collection / "plan.json").read_text())
    counts = {}
    for case in plan["cases"]:
        index = int(case["training_group"].split("-", 1)[0])
        split = "audit_train" if index in config["training_group_indices"] else "audit_validation"
        rows = extract_episode(collection / case["id"], case, model, split)
        samples.extend(rows)
        counts[case["id"]] = {"split": split, "samples": len(rows)}
    if config.get("calibration_context_unit") == "initial_seed":
        for row in samples:
            row["source_context"] = row["case"]
            row["case"] = "seed-" + str(row["seed"])
    train_seeds = {row["seed"] for row in samples if row["split"] == "audit_train"}
    validation_seeds = {row["seed"] for row in samples if row["split"] == "audit_validation"}
    if train_seeds & validation_seeds:
        raise ValueError("Native initialization crosses the supervised split")
    output = args.study / "samples.jsonl"
    output.write_text("".join(json.dumps(row) + "\n" for row in samples))
    report = {"status": "complete", "scope": "Offline GT labels; only public features/RGB enter model",
              "sample_count": len(samples), "by_episode": counts, "samples_sha256": digest(output),
              "train_contexts": len({row["case"] for row in samples if row["split"] == "audit_train"}),
              "validation_contexts": len({row["case"] for row in samples if row["split"] == "audit_validation"}),
              "alignment": "Public observation t uses geometry after native step t-1"}
    (args.study / "dataset-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ["status", "sample_count", "train_contexts", "validation_contexts"]}), flush=True)


if __name__ == "__main__":
    main()
