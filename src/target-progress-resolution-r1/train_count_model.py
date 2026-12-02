"""Fit two preregistered CPU count pilots; select without real validation labels."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from target_count_model import TargetCountModel, ordinal_targets


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_images(rows):
    crops = []
    for row in rows:
        image = np.asarray(Image.open(row["input"]["front_rgb"]).convert("RGB"))
        height, width = image.shape[:2]
        crop = image[round(height * .43):round(height * .72),
                     round(width * .12):round(width * .44)]
        crops.append(torch.from_numpy(cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA).copy())
                     .permute(2, 0, 1))
    images = torch.stack(crops)
    labels = torch.tensor([row["label_offline"]["native_valid_target_count"] for row in rows]).float()
    capacities = torch.tensor([row["metadata"].get("capacity", 20) for row in rows])
    return images, labels, capacities


def augment(images):
    images = images.float() / 255
    padded = nn.functional.pad(images, (3, 3, 3, 3), mode="replicate")
    offsets = torch.randint(0, 7, (len(images), 2))
    images = torch.stack([padded[i, :, int(y):int(y) + 64, int(x):int(x) + 64]
                          for i, (y, x) in enumerate(offsets)])
    flip = torch.rand(len(images)) < .5
    images[flip] = images[flip].flip(-1)
    gain = torch.rand(len(images), 1, 1, 1) * .4 + .8
    shift = torch.rand(len(images), 1, 1, 1) * .1 - .05
    return (images * gain + shift).clamp(0, 1)


@torch.inference_mode()
def evaluate(model, tensors):
    model.eval()
    images, labels, capacities = tensors
    probs = torch.cat([model(batch.float() / 255).sigmoid() for batch in images.split(128)])
    prediction = probs.sum(-1)
    rounded = prediction.round().clamp(0, 20)
    confidence = torch.maximum(probs, 1 - probs).amin(-1)
    monotone_error = (probs[:, 1:] - probs[:, :-1]).clamp_min(0).amax(-1)
    high = (confidence >= .9) & (monotone_error <= .05)
    full = labels == capacities
    false_full = (rounded >= capacities) & ~full
    metrics = {
        "frames": len(images), "mae": float((prediction - labels).abs().mean()),
        "rounded_accuracy": float((rounded == labels).float().mean()),
        "high_confidence_frames": int(high.sum()),
        "high_confidence_errors": int(((rounded != labels) & high).sum()),
        "false_full_frames": int(false_full.sum()),
        "high_confidence_false_full": int((false_full & high).sum()),
        "true_full_frames": int(full.sum()),
        "full_recall": float((rounded[full] >= capacities[full]).float().mean()) if full.any() else None,
    }
    return metrics, prediction, confidence


def fit(train, validation, weights, rate, output, epochs):
    torch.manual_seed(62817)
    model = TargetCountModel()
    sampler = WeightedRandomSampler(
        weights, num_samples=len(train[0]), replacement=True,
        generator=torch.Generator().manual_seed(62818),
    )
    loader = DataLoader(TensorDataset(train[0], train[1]), batch_size=64, sampler=sampler)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    history, best = [], float("inf")
    output.mkdir()
    for epoch in range(epochs):
        model.train()
        losses = []
        for images, labels in loader:
            logits = model(augment(images))
            probabilities = logits.sigmoid()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, ordinal_targets(labels))
            loss += .02 * (probabilities.sum(-1) - labels).abs().mean()
            loss += .05 * (probabilities[:, 1:] - probabilities[:, :-1]).clamp_min(0).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite count-model loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, _, _ = evaluate(model, validation)
        row = {"epoch": epoch + 1, "training_loss": float(np.mean(losses)), **metrics}
        history.append(row)
        if metrics["mae"] < best:
            best = metrics["mae"]
            temporary = output / "selected.pending"
            torch.save({
                "architecture": "public-target-count-ordinal-stride4-r1",
                "feature_contract": "frontRGB-relativeROI(0.12,0.43,0.44,0.72)-64x64-RGB",
                "weights": model.state_dict(), "learning_rate": rate, "epoch": epoch + 1,
                "selection": "Synthetic validation MAE only",
            }, temporary)
            temporary.replace(output / "selected.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps({"rate": rate, **row}), flush=True)
    return {"learning_rate": rate, "best_synthetic_mae": best,
            "checkpoint": str((output / "selected.pt").resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    summary = json.loads((args.synthetic / "summary.json").read_text())
    if summary["status"] != "complete" or summary["frames"] != 2560:
        raise ValueError("Require the complete preregistered balanced dataset")
    real = read_rows(args.real / "samples.jsonl")
    synthetic = read_rows(args.synthetic / "samples.jsonl")
    training_rows = [row for row in synthetic if row["metadata"]["split"] == "train"]
    real_training = [row for row in real if row["metadata"]["split"] == "train"]
    training_rows += real_training
    validation_rows = [row for row in synthetic if row["metadata"]["split"] == "validation"]
    diagnostic_rows = [row for row in real if row["metadata"]["split"] == "validation"]
    training_seeds = {row["metadata"]["seed"] for row in training_rows}
    for rows in [validation_rows, diagnostic_rows]:
        if training_seeds & {row["metadata"]["seed"] for row in rows}:
            raise ValueError("Initialization-seed leakage")
    train = load_images(training_rows)
    validation = load_images(validation_rows)
    diagnostic = load_images(diagnostic_rows)
    weights = torch.ones(len(training_rows), dtype=torch.double)
    weights[-len(real_training):] = 5
    split_report = {
        "training_frames": len(training_rows), "synthetic_validation": len(validation_rows),
        "real_diagnostic_frames": len(diagnostic_rows), "real_training_weight": 5,
        "model_parameters": sum(p.numel() for p in TargetCountModel().parameters()),
        "input_features": "Public RGB target crop only; no metadata or label features",
        "rates": [.0003, .001], "batch_size": 64, "epochs": args.epochs, "device": "cpu",
        "selection_uses_real_diagnostic": False,
    }
    (args.output / "config.json").write_text(json.dumps(split_report, indent=2) + "\n")
    results = [fit(train, validation, weights, rate, args.output / f"lr{rate}", args.epochs)
               for rate in [.0003, .001]]
    selected = min(results, key=lambda row: row["best_synthetic_mae"])
    os.link(selected["checkpoint"], args.output / "selected.pt")
    checkpoint = torch.load(args.output / "selected.pt", map_location="cpu", weights_only=True)
    model = TargetCountModel()
    model.load_state_dict(checkpoint["weights"])
    metrics, predictions, confidence = evaluate(model, diagnostic)
    baseline_value = float(train[1].median())
    mode_value = collections.Counter(int(x) for x in train[1]).most_common(1)[0][0]
    baselines = {
        "training_median": {"value": baseline_value,
                            "real_mae": float((diagnostic[1] - baseline_value).abs().mean())},
        "training_mode": {"value": mode_value,
                         "real_mae": float((diagnostic[1] - mode_value).abs().mean())},
    }
    output_rows = [
        {"metadata": row["metadata"], "label": row["label_offline"],
         "predicted_count": float(predicted), "confidence": float(prob)}
        for row, predicted, prob in zip(diagnostic_rows, predictions, confidence, strict=True)
    ]
    (args.output / "real-diagnostic.json").write_text(json.dumps(output_rows, indent=2) + "\n")
    report = {"status": "complete", "profiles": results, "selected": selected,
              "real_diagnostic": metrics, "baselines": baselines,
              "native_pass_sample": False, "actor_integrated": False,
              "limitation": "Real diagnostic hasone initialization seed and only2x10; synthetic scenes useCPU rendering",
              "selected_checkpoint_sha256": hashlib.sha256((args.output / "selected.pt").read_bytes()).hexdigest()}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
