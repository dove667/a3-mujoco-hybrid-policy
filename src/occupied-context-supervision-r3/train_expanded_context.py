"""Fine-tune public occupancy context on varied prefill counts, preserving legacy domains."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from native_case_closure import digest
from prefill_context_model import ARCHITECTURE, CLASSES, PrefillContextModel
from train_prefill_context_balanced import augment, evaluate, images


def validation_metrics(model, validation_rows, validation_data):
    result = {}
    for name, expanded in (("legacy", False), ("expanded_reset", True)):
        indices = torch.tensor(
            [
                i
                for i, row in enumerate(validation_rows)
                if (row["metadata"]["domain"] == "expanded_reset") == expanded
            ]
        )
        result[name] = evaluate(
            model, tuple(tensor[indices] for tensor in validation_data)
        )
    return result


def quality(metrics):
    expanded, legacy = metrics["expanded_reset"], metrics["legacy"]

    def errors(row):
        return (
            row["empty_false_routes"]
            + row["other_false_routes"]
            + row["half_wrong_routes"]
        )

    return (
        errors(expanded),
        errors(legacy),
        -expanded["half_correct_routes"],
        -legacy["half_correct_routes"],
        -expanded["macro_accuracy"],
        -legacy["macro_accuracy"],
    )


def load_model(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["architecture"] != ARCHITECTURE or tuple(saved["classes"]) != CLASSES:
        raise ValueError("Unknown initialized classifier")
    model = PrefillContextModel()
    model.load_state_dict(saved["weights"])
    return model


def fit(config, train_rows, validation_rows, train_data, validation_data, output, rate):
    torch.manual_seed(2711276600)
    model = load_model(config["initialization"])
    protected = {key: value.clone() for key, value in model.local.state_dict().items()}
    labels = train_data[2]
    groups = Counter(
        (row["metadata"]["domain"], row["label_offline"]) for row in train_rows
    )
    weights = torch.tensor(
        [
            (4.0 if row["metadata"]["domain"] == "expanded_reset" else 1.0)
            / groups[row["metadata"]["domain"], row["label_offline"]]
            for row in train_rows
        ],
        dtype=torch.double,
    )
    class_mass = torch.bincount(labels, weights=weights, minlength=4)
    if torch.any(class_mass == 0):
        raise ValueError("Missing train class")
    weights /= class_mass[labels]
    sampler = WeightedRandomSampler(
        weights,
        config["steps_each"] * config["batch_size"],
        replacement=True,
        generator=torch.Generator().manual_seed(2711276601),
    )
    loader = DataLoader(
        TensorDataset(*train_data),
        batch_size=config["batch_size"],
        sampler=sampler,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=rate, weight_decay=1e-4
    )
    output.mkdir()
    history, best = [], None

    def record(step, loss):
        nonlocal best
        metrics = validation_metrics(model, validation_rows, validation_data)
        row = {"step": step, "training_loss": loss, "validation": metrics}
        history.append(row)
        if best is None or quality(metrics) < quality(best["validation"]):
            best = row
            torch.save(
                {
                    "architecture": ARCHITECTURE,
                    "classes": CLASSES,
                    "weights": model.state_dict(),
                    "learning_rate": rate,
                    "step": step,
                    "activation_threshold": 0.95,
                    "feature_contract": "Public front RGB full160x128 plus relative targetROI64x64",
                    "selection": "Expanded/legacy validation false routes, then correct half routes and macro accuracy",
                    "initialization_sha256": config["initialization_sha256"],
                },
                output / "selected.pt",
            )
        (output / "curve.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps({"rate": rate, **row}), flush=True)
        model.train()

    record(0, None)
    losses = []
    for step, (full, crop, batch_labels) in enumerate(loader, 1):
        full, crop = augment(full, crop)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(full, crop), batch_labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            record(step, sum(losses) / len(losses))
            losses = []
    if any(
        not torch.equal(value, model.local.state_dict()[key])
        for key, value in protected.items()
    ):
        raise ValueError("Frozen local expert changed")
    return {
        "learning_rate": rate,
        "best": best,
        "checkpoint": str(output / "selected.pt"),
        "frozen_local_unchanged": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", type=Path)
    args = parser.parse_args()
    config = json.loads((args.lane / "config.json").read_text())
    rows = [
        json.loads(line)
        for line in (args.lane / "samples.jsonl").read_text().splitlines()
    ]
    if digest(Path(config["initialization"])) != config["initialization_sha256"]:
        raise ValueError("Initializer changed")
    for row in rows:
        if digest(Path(row["input"]["front_rgb"])) != row["image_sha256"]:
            raise ValueError("Supervision input changed")
    split_seeds = {
        split: {r["metadata"]["seed"] for r in rows if r["metadata"]["split"] == split}
        for split in ("train", "validation", "test")
    }
    if any(
        split_seeds[a] & split_seeds[b]
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError("Cross-domain seed leakage")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    train = [r for r in rows if r["metadata"]["split"] == "train"]
    validation = [r for r in rows if r["metadata"]["split"] == "validation"]
    held = [r for r in rows if r["metadata"]["split"] == "test"]
    train_data, validation_data = images(train), images(validation)
    model_root = args.lane / "model"
    model_root.mkdir()
    results = [
        fit(
            config,
            train,
            validation,
            train_data,
            validation_data,
            model_root / f"lr{rate}",
            rate,
        )
        for rate in config["learning_rates"]
    ]
    selected = min(results, key=lambda r: quality(r["best"]["validation"]))
    os.link(selected["checkpoint"], model_root / "selected.pt")
    new = load_model(model_root / "selected.pt")
    old = load_model(config["initialization"])
    held_data = images(held)
    result = {
        "status": "complete",
        "selected": selected,
        "rates": results,
        "selected_checkpoint": str(model_root / "selected.pt"),
        "selected_sha256": digest(model_root / "selected.pt"),
        "old_on_previously_inspected_test": evaluate(old, held_data),
        "new_on_previously_inspected_test": evaluate(new, held_data),
        "test_scope": "These108 reset images were already inspected during gate development; this is development checking, not new cold generalization.",
        "split_seeds": {k: sorted(v) for k, v in split_seeds.items()},
        "actor_changed": False,
        "native_samples_added": 0,
    }
    (model_root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
