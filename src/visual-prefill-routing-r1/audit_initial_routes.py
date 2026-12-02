"""Audit initial public-image scene predictions using an older completed cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from fit_source import make_model as make_prefill
from train_prefilled_target_rgb import batch_tensor
from train_target_capacity_rgb_advanced import make_model as make_capacity


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    records = json.loads((root / "experiments/2026-11-26-gated-centered-course-holdout-r1/configured-models.json").read_text())["files"]
    models = {row["configuration_key"]: row for row in records}
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.random.fork_rng(devices=[]):
        prefill = make_prefill().eval()
        capacity = make_capacity().eval()
    prefill_path = Path(models["A3_PREFILLED_TARGET_WEIGHTS"]["path"])
    capacity_path = Path(models["A3_CAPACITY_WEIGHTS"]["path"])
    prefill.load_state_dict(torch.load(prefill_path, map_location="cpu", weights_only=True))
    capacity.load_state_dict(torch.load(capacity_path, map_location="cpu", weights_only=True)["weights"])
    rows, skipped = [], []
    for result in json.loads((args.cohort / "summary.json").read_text())["results"]:
        folder = args.cohort / result["id"]
        frames = folder / "frames/public-frames.jsonl"
        report_path = folder / "native-report.json"
        if not frames.exists() or not report_path.exists():
            skipped.append(result["id"])
            continue
        with frames.open() as stream:
            initial = json.loads(stream.readline())
        if initial["step"] != 0:
            raise ValueError("Require the actual reset public image")
        paths = {camera: folder / "frames" / name for camera, name in initial["images"].items()}
        images = {camera: np.asarray(Image.open(path).convert("RGB")) for camera, path in paths.items()}
        views = [torch.from_numpy(cv2.resize(images[camera], (128, 96))).permute(2, 0, 1).float() / 255
                 for camera in ["front", "left_wrist"]]
        with torch.inference_mode():
            cap_probability = capacity(torch.cat(views)[None]).softmax(-1)[0]
            probability = prefill(batch_tensor([images["front"]])).softmax(-1)[0]
        cap = 10 if int(cap_probability.argmax()) == 0 else 20
        predicted = int(probability.argmax())
        # Scene metadata supplies offline labels only; both models received RGB alone.
        report = json.loads(report_path.read_text())
        scenario = report["episodes"][0]["randomization"].get("scenario") or {}
        counts = scenario.get("initial_target_counts", [0])
        column = scenario.get("prefilled_target_column")
        true_class = 0 if sum(counts) == 0 else column if sum(counts) == 5 and column in [1, 2] else None
        rows.append({
            "id": result["id"], "metadata": {"task": result["task"], "profile": result["profile"], "seed": result["seed"]},
            "input": {"front_rgb": str(paths["front"]), "left_wrist_rgb": str(paths["left_wrist"])},
            "label_offline": {"initial_target_counts": counts, "occupied_column_class": true_class},
            "prediction": {"capacity": cap, "occupied_class": predicted, "probabilities": probability.tolist(),
                           "activate_at_p95": cap == 10 and predicted != 0 and float(probability[predicted]) >= .95},
            "front_sha256": digest(paths["front"]),
        })
    empty = [row for row in rows if row["label_offline"]["occupied_column_class"] == 0]
    filled = [row for row in rows if row["label_offline"]["occupied_column_class"] in [1, 2]]
    unknown = [row for row in rows if row["label_offline"]["occupied_column_class"] is None]
    summary = {
        "scope": "Older330M cohort development audit; no fitting or actor changes",
        "frames": len(rows), "skipped": skipped, "activation_threshold_preregistered": .95,
        "empty": {"frames": len(empty), "false_routes": sum(row["prediction"]["activate_at_p95"] for row in empty)},
        "exact_half_filled": {"frames": len(filled),
            "correct_class": sum(row["prediction"]["occupied_class"] == row["label_offline"]["occupied_column_class"] for row in filled),
            "correct_routes": sum(row["prediction"]["activate_at_p95"] and row["prediction"]["occupied_class"] == row["label_offline"]["occupied_column_class"] for row in filled)},
        "other_initialized_targets": {"frames": len(unknown), "routes": sum(row["prediction"]["activate_at_p95"] for row in unknown)},
        "models": {key: models[key] for key in ["A3_CAPACITY_WEIGHTS", "A3_PREFILLED_TARGET_WEIGHTS"]},
        "source_sha256": digest(Path(__file__)), "actor_integrated": False,
    }
    (args.output / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
