"""Compare frozen RGB count models on complete cold replay diagnostics."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch

from target_count_model import TargetCountModel
from train_count_model import evaluate, load_images, read_rows


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refuse to overwrite a model comparison")
    summary = json.loads((args.dataset / "summary.json").read_text())
    if summary["status"] != "complete" or summary["contexts"] != 8:
        parser.error("Require all eight preregistered real contexts")
    rows = read_rows(args.dataset / "samples.jsonl")
    if {row["metadata"]["seed"] for row in rows} != {375050577, 378330713}:
        raise ValueError("Unexpected cold diagnostic seeds")
    for row in rows:
        if digest(Path(row["input"]["front_rgb"])) != row["image_sha256"]:
            raise ValueError("Cold diagnostic image changed")
    torch.set_num_threads(2)
    data = load_images(rows)
    reports = {}
    models = [("control", args.control), ("candidate", args.candidate)]
    if args.resolution is not None:
        models.append(("resolution", args.resolution))
    for name, folder in models:
        selection = json.loads((folder / "summary.json").read_text())
        checkpoint = folder / "selected.pt"
        if selection["status"] != "complete":
            raise ValueError("Training is not complete")
        if digest(checkpoint) != selection["selected_checkpoint_sha256"]:
            raise ValueError("Selected model changed after validation")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = TargetCountModel()
        architecture = payload["architecture"]
        if architecture == "public-target-count-ordinal-stride4-r1":
            model.network[4].stride = (1, 1)
        elif architecture != "public-target-count-ordinal-r1":
            raise ValueError("Unknown checkpoint architecture")
        model.load_state_dict(payload["weights"])
        model.eval()
        overall, predictions, confidence = evaluate(model, data)
        groups = collections.defaultdict(list)
        for index, row in enumerate(rows):
            groups[row["metadata"]["context"]].append(index)
        per_context = {}
        for context, indices in groups.items():
            metrics, _, _ = evaluate(model, tuple(tensor[indices] for tensor in data))
            per_context[context] = metrics
        per_capacity = {}
        for capacity in [10, 20]:
            indices = [i for i, row in enumerate(rows)
                       if row["metadata"]["capacity"] == capacity]
            per_capacity[str(capacity)] = evaluate(
                model, tuple(tensor[indices] for tensor in data))[0]
        reports[name] = {
            "checkpoint_sha256": digest(checkpoint),
            "effective_architecture": architecture,
            "selection": selection["selected"], "overall": overall,
            "per_context": per_context, "per_capacity": per_capacity,
            "context_mean_mae": sum(row["mae"] for row in per_context.values()) / len(per_context),
            "predictions": [{"metadata": row["metadata"],
                             "label_offline": row["label_offline"],
                             "predicted_count": float(prediction),
                             "confidence": float(probability)}
                            for row, prediction, probability in
                            zip(rows, predictions, confidence, strict=True)],
        }
    report = {"scope": "Cold diagnostic comparison, no model fitting or native pass samples",
              "contexts": 8, "frames": len(rows), "results": reports,
              "actor_integrated": False, "native_pass_samples": False,
              "model_selection_uses_this_test": False}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {key: value for key, value in result.items()
                           if key not in {"predictions", "per_context"}}
                      for name, result in reports.items()}))


if __name__ == "__main__":
    main()
