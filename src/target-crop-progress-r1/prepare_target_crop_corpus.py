"""Freeze public target crops for a matched full-frame versus crop count experiment."""

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from audit_public_process import read_preserved_bytes
from native_case_closure import digest
from public_target_crop import nominal_front_camera, target_crop
from target_scene_refinement import PublicTargetSceneReader

ROOT = Path(__file__).resolve().parents[2]


def main():
    output = ROOT / "experiments/2026-11-29-target-crop-count-corpus-r1"
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise RuntimeError("Below user disk floor")
    parent = ROOT / "experiments/2026-11-29-augmented-progress-corpus-r1"
    subprocess.run(["sha256sum", "-c", str(parent / "inputs.sha256")],
                   check=True, stdout=subprocess.DEVNULL)
    corpus = json.loads((parent / "corpus.json").read_text())
    models = json.loads((ROOT / "experiments/2026-11-29-target-instance-full100-r1/configured-models.json").read_text())
    checkpoint = Path(next(row["path"] for row in models
                           if row["configuration_key"] == "A3_TARGET_SCENE_WEIGHTS"))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    reader = PublicTargetSceneReader(checkpoint)
    camera = nominal_front_camera()
    rows, crops, full, predictions = [], [], [], []
    for index, row in enumerate(corpus["rows"]):
        # One shared instance classifier is trained first on unambiguous single-box labels.
        if row["offline_labels"]["present"] != [1, 0]:
            continue
        observation = {}
        for name in ["front", "left_wrist"]:
            raw = read_preserved_bytes(Path(row["public_inputs"][name]))
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR),
                               cv2.COLOR_BGR2RGB)
            observation["observation.images." + name] = rgb
        coarse = reader.read(observation)
        image = observation["observation.images.front"]
        crop, valid = target_crop(image, camera, coarse["instances"][0])
        crops.append(torch.from_numpy(crop.copy()).permute(2, 0, 1))
        full.append(torch.from_numpy(cv2.resize(image, (96, 128))).permute(2, 0, 1))
        rows.append({**row, "parent_row": index})
        predictions.append({"parent_row": index, "public_prediction": coarse,
                            "valid_projection_fraction": valid})
    splits = {}
    for row in rows:
        metadata = row["metadata"]
        splits.setdefault(metadata["seed"], set()).add(metadata["split"])
    if (any(len(value) != 1 for value in splits.values())
            or set(splits) & set(corpus["excluded_current_evaluation_seeds"])):
        raise ValueError("Global seed or evaluation exclusion changed")
    count = torch.tensor([row["offline_labels"]["contained"][0] for row in rows]).long()
    train = torch.tensor([row["metadata"]["split"] == "train" for row in rows])
    augmented = torch.tensor(["balanced-forward-only" in row["metadata"].get("domain", "")
                              for row in rows])
    output.mkdir()
    torch.save({"crop": torch.stack(crops), "full": torch.stack(full),
                "count": count, "train": train, "augmented": augmented},
               output / "images.pt")
    record = {"scope": "Single-target supervision with shared per-instance crop interface;no actor integration or dual-box claim",
              "rows": rows, "parent_corpus": str(parent / "corpus.json"),
              "parent_corpus_sha256": digest(parent / "corpus.json"),
              "excluded_current_evaluation_seeds": corpus["excluded_current_evaluation_seeds"]}
    (output / "corpus.json").write_text(json.dumps(record, indent=2) + "\n")
    (output / "public-predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
    coverage = {}
    for split, selected in [("train", train), ("validation", ~train)]:
        coverage[split] = {"frames": int(selected.sum()),
                          "counts": dict(sorted(Counter(count[selected].tolist()).items()))}
    admission = {"status": "admitted", "rows": len(rows),
                 "excluded_dual_target_rows": len(corpus["rows"]) - len(rows),
                 "coverage": coverage, "actual_cache_bytes": (output / "images.pt").stat().st_size,
                 "crop_shape": [3, 128, 96], "public_pose_source": str(checkpoint),
                 "public_pose_source_sha256": digest(checkpoint),
                 "minimum_projection_fraction": min(x["valid_projection_fraction"] for x in predictions),
                 "pose_based_row_filtering": False, "native_diagnostics_included": False,
                 "runner_sha256": digest(Path(__file__))}
    (output / "admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    references = [Path(__file__).resolve(), Path(__file__).with_name("public_target_crop.py"),
                  parent / "inputs.sha256", parent / "corpus.json", checkpoint,
                  output / "images.pt", output / "corpus.json", output / "public-predictions.json"]
    (output / "inputs.sha256").write_text("".join(
        digest(path) + "  " + str(path) + "\n" for path in sorted(references)))
    print(json.dumps(admission))


if __name__ == "__main__":
    main()
