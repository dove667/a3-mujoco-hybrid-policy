"""Train a small RGB-only target-capacity classifier with seed-isolated validation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F


def load_data(root):
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    if len(rows) != 96 or len({row["seed"] for row in rows}) != 96:
        raise ValueError("Expected 96 distinct episode seeds")
    splits = {}
    counts = Counter()
    image_splits = {}
    for row in rows:
        if row["profile"] != "advanced" or row["prompt"] != "Fill the target box.":
            raise ValueError("Unexpected initialization or instruction")
        options = row.get("reset_options", {})
        if options.get("randomization_profile") != "advanced" or not options.get("randomize_boxes"):
            raise ValueError("Dataset did not use Advanced box randomization at reset")
        split = row["split"]
        label = {10: 0, 20: 1}[row["offline_labels"]["capacity"]]
        counts[split, label] += 1
        views = []
        for camera in ("front", "left_wrist"):
            path = root / row["images"][camera]
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Missing image {path}")
            fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
            prior = image_splits.setdefault(fingerprint, split)
            if prior != split:
                raise ValueError("Identical RGB image appears in different data splits")
            image = cv2.cvtColor(cv2.resize(image, (128, 96)), cv2.COLOR_BGR2RGB)
            views.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255)
        splits.setdefault(split, []).append((torch.cat(views), label, row["seed"]))
    for split, expected in (("train", 32), ("validation", 8), ("test", 8)):
        if any(counts[split, label] != expected for label in (0, 1)):
            raise ValueError(f"Unbalanced split {split}")
    return {
        name: (torch.stack([item[0] for item in values]),
               torch.tensor([item[1] for item in values]), [item[2] for item in values])
        for name, values in splits.items()
    }


def make_model():
    return nn.Sequential(
        nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(48 * 12 * 16, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2),
    )


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    images, labels, seeds = bank
    logits = model(images)
    probability = logits.softmax(1)
    inferred = logits.argmax(1)
    return {
        "correct": int((inferred == labels).sum()), "total": len(labels),
        "loss": float(F.cross_entropy(logits, labels)),
        "cases": [{"seed": seed, "capacity": 10 if int(label) == 0 else 20,
                   "predicted": 10 if int(prediction) == 0 else 20,
                   "probability_20": float(p[1])}
                  for seed, label, prediction, p in zip(seeds, labels, inferred, probability, strict=True)],
    }


def train(data, learning_rate):
    torch.manual_seed(261124)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    images, labels, _ = data["train"]
    generator = torch.Generator().manual_seed(261125)
    best = None
    curve = []
    for step in range(1, 241):
        model.train()
        indices = torch.randint(len(labels), (16,), generator=generator)
        batch = images[indices]
        brightness = 0.9 + 0.2 * torch.rand((len(indices), 1, 1, 1), generator=generator)
        batch = (batch * brightness).clamp(0, 1)
        loss = F.cross_entropy(model(batch), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            validation = measure(model, data["validation"])
            curve.append({"step": step, "train_loss": float(loss.detach()),
                          "validation_correct": validation["correct"], "validation_loss": validation["loss"]})
            rank = validation["correct"], -validation["loss"]
            if best is None or rank > best[0]:
                best = rank, step, {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best[2])
    return model, best[1], curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(4)
    data = load_data(args.dataset)
    candidates = []
    for rate in (0.001, 0.0003):
        model, step, curve = train(data, rate)
        validation = measure(model, data["validation"])
        candidates.append((validation["correct"], -validation["loss"], rate, step, model, curve))
    _, _, rate, step, model, _ = max(candidates, key=lambda item: item[:2])
    torch.save({"weights": model.state_dict(), "learning_rate": rate, "step": step,
                "image_size": [128, 96], "cameras": ["front", "left_wrist"]}, args.output / "capacity.pt")
    report = {
        "input": "front and left_wrist RGB only", "profile": "advanced",
        "selected_learning_rate": rate, "selected_step": step,
        "candidates": [{"learning_rate": item[2], "step": item[3], "validation_correct": item[0],
                        "validation_loss": -item[1], "curve": item[5]} for item in candidates],
        "validation": measure(model, data["validation"]), "test": measure(model, data["test"]),
        "parameters": sum(value.numel() for value in model.parameters()),
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"learning_rate": rate, "test_correct": report["test"]["correct"],
                      "test_total": report["test"]["total"]}), flush=True)


if __name__ == "__main__":
    main()
