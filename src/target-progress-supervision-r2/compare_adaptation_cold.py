"""Compare original and adapted RGB count models only on the complete cold cohort."""

import argparse
import json
from pathlib import Path

import torch
from real_count_training import balanced_mae, digest
from target_count_model import TargetCountModel
from train_count_model import evaluate, load_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("cold", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior cold model comparison")
    config = json.loads((args.study / "config.json").read_text())
    summary = json.loads((args.cold / "summary.json").read_text())
    if summary["status"] != "complete" or summary["contexts"] != 10:
        raise ValueError("Require all ten preregistered cold contexts")
    rows = [
        json.loads(line)
        for line in (args.cold / "samples.jsonl").read_text().splitlines()
    ]
    declared = config["cold_count_diagnostic"]["cases"]
    if {r["metadata"]["context"] for r in rows} != {r["id"] for r in declared}:
        raise ValueError("Cold context set differs from declaration")
    for row in rows:
        if digest(Path(row["input"]["front_rgb"])) != row["image_sha256"]:
            raise ValueError("Cold RGB image changed")
    torch.set_num_threads(2)
    tensors = load_images(rows)
    training = json.loads((args.study / "model/summary.json").read_text())
    paths = {
        "baseline": (
            Path(config["initial_checkpoint"]),
            config["initial_checkpoint_sha256"],
        ),
        "adapted": (
            args.study / "model/selected.pt",
            training["selected_checkpoint_sha256"],
        ),
    }
    reports = {}
    for name, (path, expected) in paths.items():
        if digest(path) != expected:
            raise ValueError("Frozen comparison checkpoint changed")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["architecture"] != config["architecture"]:
            raise ValueError("Unexpected cold comparison architecture")
        model = TargetCountModel().eval()
        model.load_state_dict(payload["weights"])
        metrics, prediction, confidence = evaluate(model, tensors)
        by_capacity = {}
        for capacity in [10, 20]:
            indices = [
                i for i, r in enumerate(rows) if r["metadata"]["capacity"] == capacity
            ]
            by_capacity[str(capacity)] = evaluate(
                model, tuple(t[indices] for t in tensors)
            )[0]
        reports[name] = {
            "checkpoint_sha256": digest(path),
            "overall": metrics,
            "seed_count_balanced_mae": balanced_mae(prediction, tensors[1], rows),
            "by_capacity": by_capacity,
            "predictions": [
                {
                    "metadata": row["metadata"],
                    "label_offline": row["label_offline"],
                    "predicted_count": float(pred),
                    "confidence": float(conf),
                }
                for row, pred, conf in zip(rows, prediction, confidence, strict=True)
            ],
        }
    report = {
        "scope": "Ten fixed independent cold initial contexts, no fitting or selection on their data",
        "frames": len(rows),
        "results": reports,
        "actor_integrated": False,
        "native_evaluation_samples_added": 0,
        "decision": "Assess contextual errors and confidence before any policy integration",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {"overall": r["overall"], "by_capacity": r["by_capacity"]}
                for name, r in reports.items()
            }
        )
    )


if __name__ == "__main__":
    main()
