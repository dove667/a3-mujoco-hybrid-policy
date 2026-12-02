"""Compare the same two training settings after targeted occupancy augmentation."""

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

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from prefill_context_model import PrefillContextModel, ARCHITECTURE, CLASSES


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def synthetic_class(row, slots):
    meta = row["metadata"]
    count = row["label_offline"]["native_valid_target_count"]
    if meta["tilted_extras"]:
        return 3
    if count == 0:
        return 0
    if meta["capacity"] != 10 or count != 5 or abs(meta["target_yaw_delta_rad"]) > np.deg2rad(15):
        return 3
    mode = meta["layout"]
    order = {
        "column": np.lexsort((slots[:, 1], slots[:, 0])),
        "reverse_column": np.lexsort((slots[:, 1], -slots[:, 0])),
        "row": np.lexsort((slots[:, 0], slots[:, 1])),
        "scattered": np.random.default_rng(meta["seed"] + 82317).permutation(len(slots)),
    }[mode]
    selected = slots[order[:count], 0]
    return (1 if selected[0] < 0 else 2) if np.unique(selected).size == 1 else 3


def prepare_rows(root):
    original = root / "experiments/2026-11-26-target-progress-balanced-r1/data"
    slots = {task: np.asarray(make_cookie_benchmark(
        task, profile="basic", protocol="course-v1", max_steps=1).config.cookie_transfer.target_slots_local_m)
        for task in ["2x5", "2x10"]}
    rows = []
    for row in read_rows(original / "samples.jsonl"):
        meta = row["metadata"]
        rows.append({"input": row["input"], "label_offline": synthetic_class(row, slots[meta["task"]]),
                     "metadata": {**meta, "domain": "synthetic"}})
    old = root / "experiments/2026-11-25-frozen-course-holdout-r1"
    plan = json.loads((old / "plan.json").read_text())
    validation_seeds = set(plan["seeds"][3:5])
    for row in json.loads((root / "experiments/2026-11-26-prefill-visual-route-offline-r1/rows.json").read_text()):
        label = row["label_offline"]["occupied_column_class"]
        rows.append({"input": {"front_rgb": row["input"]["front_rgb"]},
                     "label_offline": 3 if label is None else label,
                     "metadata": {**row["metadata"], "domain": "native330M",
                         "split": "validation" if row["metadata"]["seed"] in validation_seeds else "train"}})
    targeted = root / "experiments/2026-11-26-prefill-targeted-data-r2/data"
    summary = json.loads((targeted / "summary.json").read_text())
    if summary["status"] != "complete" or summary["frames"] != 448:
        raise ValueError("Targeted collection is incomplete; no partial training")
    for row in read_rows(targeted / "samples.jsonl"):
        rows.append({"input": row["input"],
                     "label_offline": row["label_offline"]["occupied_class"],
                     "metadata": {**row["metadata"], "domain": "targeted_occupancy"}})
    train_seeds = {row["metadata"]["seed"] for row in rows if row["metadata"]["split"] == "train"}
    validation = {row["metadata"]["seed"] for row in rows if row["metadata"]["split"] == "validation"}
    if train_seeds & validation:
        raise ValueError("Initialization seed leakage")
    return rows, sorted(validation_seeds)


def images(rows):
    full, crop, labels = [], [], []
    for row in rows:
        image = np.asarray(Image.open(row["input"]["front_rgb"]).convert("RGB"))
        h, w = image.shape[:2]
        target = image[round(h * .43):round(h * .72), round(w * .12):round(w * .44)]
        full.append(torch.from_numpy(cv2.resize(image, (160, 128)).copy()).permute(2, 0, 1))
        crop.append(torch.from_numpy(cv2.resize(target, (64, 64)).copy()).permute(2, 0, 1))
        labels.append(row["label_offline"])
    return torch.stack(full), torch.stack(crop), torch.tensor(labels, dtype=torch.long)


def augment(full, crop):
    factor = torch.empty(len(full), 1, 1, 1).uniform_(.8, 1.2)
    offset = torch.empty(len(full), 1, 1, 1).uniform_(-.04, .04)
    return ((full.float() / 255 * factor + offset).clamp(0, 1),
            (crop.float() / 255 * factor + offset).clamp(0, 1))


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    predictions, probabilities = [], []
    for full, crop in zip(data[0].split(128), data[1].split(128), strict=True):
        prob = model(full.float() / 255, crop.float() / 255).softmax(-1)
        probabilities.append(prob)
        predictions.append(prob.argmax(-1))
    probability = torch.cat(probabilities)
    prediction = torch.cat(predictions)
    labels = data[2]
    route = ((prediction == 1) | (prediction == 2)) & (probability.max(-1).values >= .95)
    half = (labels == 1) | (labels == 2)
    macro = float(torch.stack([(prediction[labels == label] == label).float().mean()
                              for label in range(4)]).mean())
    return {"frames": len(labels), "accuracy": float((prediction == labels).float().mean()),
            "macro_accuracy": macro, "empty_false_routes": int((route & (labels == 0)).sum()),
            "other_false_routes": int((route & (labels == 3)).sum()),
            "half_wrong_routes": int((route & half & (prediction != labels)).sum()),
            "half_correct_routes": int((route & half & (prediction == labels)).sum()),
            "half_frames": int(half.sum())}


def quality(metrics):
    return (metrics["empty_false_routes"] + metrics["other_false_routes"] + metrics["half_wrong_routes"],
            -metrics["half_correct_routes"], -metrics["macro_accuracy"])


def fit(train_rows, validation_rows, train_data, validation_data, local_weights, output, rate):
    torch.manual_seed(62861)
    model = PrefillContextModel(local_weights)
    protected = {key: value.clone() for key, value in model.local.state_dict().items()}
    raw = torch.tensor([5. if row["metadata"]["domain"] == "native330M" else 1.
                        for row in train_rows], dtype=torch.double)
    labels = train_data[2]
    totals = torch.bincount(labels, weights=raw, minlength=4)
    if torch.any(totals == 0):
        raise ValueError("Missing training class")
    sampler = WeightedRandomSampler(raw / totals[labels], len(labels), replacement=True,
                                    generator=torch.Generator().manual_seed(62862))
    loader = DataLoader(TensorDataset(*train_data), batch_size=64, sampler=sampler)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=rate, weight_decay=1e-4)
    output.mkdir()
    history, best = [], None
    for epoch in range(40):
        model.train()
        losses = []
        for full, crop, labels in loader:
            full, crop = augment(full, crop)
            loss = nn.functional.cross_entropy(model(full, crop), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, validation_data)
        item = {"epoch": epoch + 1, "loss": float(np.mean(losses)), **metrics}
        history.append(item)
        if best is None or quality(metrics) < quality(best):
            best = item
            torch.save({"architecture": ARCHITECTURE, "classes": CLASSES,
                        "weights": model.state_dict(), "learning_rate": rate, "epoch": epoch + 1,
                        "activation_threshold": .95,
                        "feature_contract": "Public front RGB full160x128 plus relative targetROI64x64",
                        "selection": "Development validation: false routes, correct half routes, macro accuracy"},
                       output / "selected.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps({"rate": rate, **item}), flush=True)
    if any(not torch.equal(value, model.local.state_dict()[key]) for key, value in protected.items()):
        raise ValueError("Frozen local model changed")
    return {"learning_rate": rate, "best": best, "checkpoint": str((output / "selected.pt").resolve()),
            "frozen_local_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rows, native_validation_seeds = prepare_rows(root)
    for row in rows:
        row["image_sha256"] = digest(Path(row["input"]["front_rgb"]))
    (args.output / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    training = [row for row in rows if row["metadata"]["split"] == "train"]
    validation = [row for row in rows if row["metadata"]["split"] == "validation"]
    counts = {split: dict(collections.Counter(row["label_offline"] for row in subset))
              for split, subset in [("train", training), ("validation", validation)]}
    if any(len(values) != 4 for values in counts.values()):
        raise ValueError("Each split must contain all four classes")
    manifest = json.loads((root / "experiments/2026-11-26-gated-centered-course-holdout-r1/configured-models.json").read_text())["files"]
    local = Path(next(row["path"] for row in manifest if row["configuration_key"] == "A3_PREFILLED_TARGET_WEIGHTS"))
    config = {"scope": "Supervised development pilot; not native pass evidence",
              "rates": [.0003, .001], "batch_size": 64, "epochs": 40,
              "class_counts": counts, "native_validation_seeds": native_validation_seeds,
              "image_only": True, "current390M410M430M550M_used": False,
              "frozen_local_sha256": digest(local), "device": "cpu", "actor_integrated": False}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    train_data, validation_data = images(training), images(validation)
    results = [fit(training, validation, train_data, validation_data, local,
                   args.output / f"lr{rate}", rate) for rate in [.0003, .001]]
    best = min(results, key=lambda row: quality(row["best"]))
    os.link(best["checkpoint"], args.output / "selected.pt")
    report = {"status": "complete", "profiles": results, "selected": best,
              "selected_sha256": digest(args.output / "selected.pt"),
              "native_pass_samples": False, "actor_integrated": False,
              "validation_is_development_not_cold_test": True}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
