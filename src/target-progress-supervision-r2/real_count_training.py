"""Fine-tune a public RGB count model with balanced real and synthetic supervision."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from target_count_model import TargetCountModel, ordinal_targets
from train_count_model import augment, evaluate, load_images


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def balanced_weights(rows):
    if not rows:
        raise ValueError("Require nonempty supervision")
    cells = Counter(
        (r["metadata"]["seed"], r["label_offline"]["native_valid_target_count"])
        for r in rows
    )
    counts_by_seed = defaultdict(set)
    for seed, count in cells:
        counts_by_seed[seed].add(count)
    return torch.tensor(
        [
            1
            / (
                len(counts_by_seed)
                * len(counts_by_seed[r["metadata"]["seed"]])
                * cells[
                    (
                        r["metadata"]["seed"],
                        r["label_offline"]["native_valid_target_count"],
                    )
                ]
            )
            for r in rows
        ],
        dtype=torch.double,
    )


def balanced_mae(prediction, labels, rows):
    weights = balanced_weights(rows)
    return float(((prediction.double() - labels.double()).abs() * weights).sum())


def validation_metrics(model, real, synthetic, real_rows, synthetic_rows):
    real_metrics, real_prediction, _ = evaluate(model, real)
    synthetic_metrics, synthetic_prediction, _ = evaluate(model, synthetic)
    real_balanced = balanced_mae(real_prediction, real[1], real_rows)
    synthetic_balanced = balanced_mae(
        synthetic_prediction, synthetic[1], synthetic_rows
    )
    return {
        "score": (real_balanced + synthetic_balanced) / 2,
        "real_balanced_mae": real_balanced,
        "synthetic_balanced_mae": synthetic_balanced,
        "real": real_metrics,
        "synthetic": synthetic_metrics,
    }


def fit(config, rate, initial, rows, tensors, validation, validation_rows, output):
    torch.manual_seed(2026112657)
    model = TargetCountModel()
    model.load_state_dict(initial["weights"])
    real_rows, synthetic_rows = rows
    weights = torch.cat(
        [balanced_weights(real_rows) * 0.5, balanced_weights(synthetic_rows) * 0.5]
    )
    sampler = WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True,
        generator=torch.Generator().manual_seed(2026112658),
    )
    loader = DataLoader(
        TensorDataset(tensors[0], tensors[1]),
        batch_size=config["batch_size"],
        sampler=sampler,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, weight_decay=config["weight_decay"]
    )
    output.mkdir()
    history = []
    best = float("inf")
    for epoch in range(config["epochs"]):
        model.train()
        losses = []
        for images, labels in loader:
            logits = model(augment(images))
            probabilities = logits.sigmoid()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, ordinal_targets(labels)
            )
            loss += 0.02 * (probabilities.sum(-1) - labels).abs().mean()
            loss += (
                0.05
                * (probabilities[:, 1:] - probabilities[:, :-1]).clamp_min(0).mean()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite real count adaptation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = validation_metrics(model, *validation, *validation_rows)
        row = {"epoch": epoch + 1, "training_loss": float(np.mean(losses)), **metrics}
        history.append(row)
        if metrics["score"] < best:
            best = metrics["score"]
            temporary = output / "selected.pending"
            torch.save(
                {
                    "architecture": initial["architecture"],
                    "feature_contract": initial["feature_contract"],
                    "weights": model.state_dict(),
                    "learning_rate": rate,
                    "epoch": epoch + 1,
                    "selection": config["selection"],
                    "initial_checkpoint_sha256": config["initial_checkpoint_sha256"],
                },
                temporary,
            )
            temporary.replace(output / "selected.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps({"rate": rate, **row}), flush=True)
    return {
        "learning_rate": rate,
        "best_score": best,
        "checkpoint": str(output / "selected.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    config = json.loads((args.study / "config.json").read_text())
    output = args.study / "model"
    if output.exists():
        raise FileExistsError("Preserve prior training")
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    dataset = args.study / "data"
    summary = json.loads((dataset / "summary.json").read_text())
    if summary["status"] != "complete" or summary["episodes"] != 48:
        raise ValueError("Require all48 native data episodes")
    if digest(dataset / "samples.jsonl") != summary["samples_sha256"]:
        raise ValueError("Real data changed")
    real_rows = [
        json.loads(r) for r in (dataset / "samples.jsonl").read_text().splitlines()
    ]
    synthetic_path = Path(config["synthetic_replay"]) / "samples.jsonl"
    if digest(synthetic_path) != config["synthetic_samples_sha256"]:
        raise ValueError("Synthetic replay dataset changed")
    synthetic_rows = [json.loads(r) for r in synthetic_path.read_text().splitlines()]
    for row in real_rows + synthetic_rows:
        if digest(Path(row["input"]["front_rgb"])) != row["image_sha256"]:
            raise ValueError("Input RGB image changed")
    real_train = [r for r in real_rows if r["metadata"]["split"] == "train"]
    real_validation = [r for r in real_rows if r["metadata"]["split"] == "validation"]
    synthetic_train = [r for r in synthetic_rows if r["metadata"]["split"] == "train"]
    synthetic_validation = [
        r for r in synthetic_rows if r["metadata"]["split"] == "validation"
    ]
    train_rows = real_train + synthetic_train
    valid_rows = real_validation + synthetic_validation
    if {r["metadata"]["seed"] for r in train_rows} & {
        r["metadata"]["seed"] for r in valid_rows
    }:
        raise ValueError("Initial seed leaked across train/validation")
    cold_seeds = {r["seed"] for r in config["cold_count_diagnostic"]["cases"]}
    if cold_seeds & {r["metadata"]["seed"] for r in real_rows + synthetic_rows}:
        raise ValueError("Cold evaluation seed entered model selection")
    checkpoint = Path(config["initial_checkpoint"])
    if digest(checkpoint) != config["initial_checkpoint_sha256"]:
        raise ValueError("Frozen initial count model changed")
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if initial["architecture"] != config["architecture"]:
        raise ValueError("Unexpected count architecture")
    train = load_images(train_rows)
    validation = load_images(real_validation), load_images(synthetic_validation)
    model = TargetCountModel().eval()
    model.load_state_dict(initial["weights"])
    if sum(p.numel() for p in model.parameters()) != config["parameters"]:
        raise ValueError("Unexpected count model size")
    baseline = validation_metrics(
        model, *validation, real_validation, synthetic_validation
    )
    output.mkdir()
    profiles = [
        fit(
            config,
            rate,
            initial,
            (real_train, synthetic_train),
            train,
            validation,
            (real_validation, synthetic_validation),
            output / f"lr{rate}",
        )
        for rate in config["learning_rates"]
    ]
    selected = min(profiles, key=lambda p: p["best_score"])
    os.link(selected["checkpoint"], output / "selected.pt")
    saved = torch.load(output / "selected.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"])
    result = {
        "status": "complete",
        "scope": "Supervised image-only adaptation, not native actor integration",
        "baseline": baseline,
        "profiles": profiles,
        "selected": selected,
        "selected_validation": validation_metrics(
            model, *validation, real_validation, synthetic_validation
        ),
        "selected_checkpoint_sha256": digest(output / "selected.pt"),
        "real_training_frames": len(real_train),
        "synthetic_training_frames": len(synthetic_train),
        "real_validation_frames": len(real_validation),
        "synthetic_validation_frames": len(synthetic_validation),
        "model_features": "Public front RGB crop only",
        "cold_diagnostic": "Pending all ten preregistered parent contexts; no fitting or selection on those seeds",
        "actor_integrated": False,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "complete",
                "selected": selected,
                "baseline_score": baseline["score"],
                "selected_score": result["selected_validation"]["score"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
