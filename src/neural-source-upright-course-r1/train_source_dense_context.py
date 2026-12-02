"""Test a wider receptive field under the frozen dense baseline training protocol."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.ReLU(),
    )


class SpatialContext(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for dilation in (2, 4, 8):
            layers.extend((nn.Conv2d(32, 32, 3, padding=dilation, dilation=dilation),
                           nn.GroupNorm(4, 32), nn.ReLU()))
        self.spatial = nn.Sequential(*layers)
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(32, 32, 1))

    def forward(self, features):
        return features + self.spatial(features) + self.global_context(features)


class SourceDenseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(3, 8)
        self.second = block(8, 16)
        self.third = block(16, 32)
        self.up_second = block(48, 16)
        self.up_first = block(24, 8)
        self.output = nn.Conv2d(8, 3, 1)
        # Preserve baseline parameter initialization before adding larger visual context.
        self.third = nn.Sequential(self.third, SpatialContext())

    def forward(self, rgb):
        first = self.first(rgb)
        second = self.second(F.avg_pool2d(first, 2))
        third = self.third(F.avg_pool2d(second, 2))
        up_second = self.up_second(torch.cat((F.interpolate(third, size=second.shape[2:]), second), dim=1))
        up_first = self.up_first(torch.cat((F.interpolate(up_second, size=first.shape[2:]), first), dim=1))
        return self.output(up_first)


def object_counts(probabilities, labels, instances):
    counts = {"upright_total": 0, "tilted_total": 0, "accepted_upright": 0, "false_upright": 0}
    for instance in torch.unique(instances).tolist():
        if instance == 0:
            continue
        pixels = (instances == instance) & ((labels == 1) | (labels == 2))
        if int(pixels.sum()) < 6:
            continue
        true_upright = bool((labels[pixels] == 1).all())
        accepted = float(probabilities[1][pixels].mean()) >= 0.95
        counts["upright_total" if true_upright else "tilted_total"] += 1
        if accepted:
            counts["accepted_upright" if true_upright else "false_upright"] += 1
    return counts


def load_data(root):
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    seeds = Counter(row["seed"] for row in rows)
    if len(rows) != 128 or set(seeds) != set(range(87725000, 87725064)) or set(seeds.values()) != {2}:
        raise ValueError("Expected exactly 64 new matched seed pairs")
    split_sets = {}
    banks = {}
    for row in rows:
        split = row["split"]
        split_sets.setdefault(split, set()).add(row["seed"])
        if row["profile"] != "advanced" or not row["reset_options"]["randomize_boxes"]:
            raise ValueError("Expected Advanced reset with randomized boxes")
        for view in row["views"]:
            image = cv2.imread(str(root / view["rgb"]))
            labels = cv2.imread(str(root / view["labels"]), cv2.IMREAD_GRAYSCALE)
            instances = cv2.imread(str(root / view["instances"]), cv2.IMREAD_GRAYSCALE)
            if any(value is None for value in (image, labels, instances)):
                raise ValueError(f"Missing dense image for seed {row['seed']}")
            if image.shape != (256, 256, 3) or labels.shape != image.shape[:2] or instances.shape != labels.shape:
                raise ValueError("Dense RGB and masks must have the same native 256px resolution")
            if not set(np.unique(labels)) <= {0, 1, 2, 255}:
                raise ValueError("Unexpected orientation label")
            banks.setdefault(split, []).append({
                "rgb": torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255,
                "labels": torch.from_numpy(labels).long(), "instances": torch.from_numpy(instances).long(),
                "seed": row["seed"], "variant": row["variant"], "camera": view["camera"],
            })
    if {key: len(value) for key, value in split_sets.items()} != {"train": 48, "validation": 8, "test": 8}:
        raise ValueError("Unexpected split sizes")
    if any(split_sets[a] & split_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Seed pairs must remain in one split")
    return banks


@torch.inference_mode()
def measure(model, bank, weights):
    model.eval()
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    loss_sum = 0.0
    weight_sum = 0.0
    cases = []
    for start in range(0, len(bank), 4):
        batch = bank[start:start + 4]
        rgb = torch.stack([row["rgb"] for row in batch])
        labels = torch.stack([row["labels"] for row in batch])
        logits = model(rgb)
        probabilities = logits.softmax(1)
        valid = labels != 255
        loss_sum += float(F.cross_entropy(logits, labels, weight=weights, ignore_index=255, reduction="sum"))
        weight_sum += float(weights[labels[valid]].sum())
        prediction = logits.argmax(1)
        confusion += torch.bincount((labels[valid] * 3 + prediction[valid]), minlength=9).reshape(3, 3)
        for index, row in enumerate(batch):
            cases.append({"seed": row["seed"], "variant": row["variant"], "camera": row["camera"],
                          **object_counts(probabilities[index], row["labels"], row["instances"])})
    totals = {key: sum(row[key] for row in cases)
              for key in ("upright_total", "tilted_total", "accepted_upright", "false_upright")}
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    return {"loss": loss_sum / max(weight_sum, 1), "confusion": confusion.tolist(),
            "iou": (intersection / union.clamp_min(1)).tolist(), **totals, "cases": cases}


def rank(metrics):
    return -metrics["false_upright"], metrics["accepted_upright"], -metrics["loss"]


def train(data, rate, weights):
    torch.manual_seed(261129)
    model = SourceDenseModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    generator = torch.Generator().manual_seed(261130)
    train_rgb = torch.stack([row["rgb"] for row in data["train"]])
    train_labels = torch.stack([row["labels"] for row in data["train"]])
    best = None
    curve = []
    for step in range(1, 601):
        model.train()
        indices = torch.randint(len(train_rgb), (4,), generator=generator)
        brightness = 0.8 + 0.4 * torch.rand((4, 1, 1, 1), generator=generator)
        rgb = (train_rgb[indices] * brightness).clamp(0, 1)
        labels = train_labels[indices]
        if bool(torch.rand((), generator=generator) < 0.5):
            rgb, labels = rgb.flip(-1), labels.flip(-1)
        loss = F.cross_entropy(model(rgb), labels, weight=weights, ignore_index=255)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            metrics = measure(model, data["validation"], weights)
            curve.append({"step": step, "train_loss": float(loss.detach()),
                          **{key: value for key, value in metrics.items() if key != "cases"}})
            print(json.dumps({"learning_rate": rate, **curve[-1]}), flush=True)
            if best is None or rank(metrics) > best[0]:
                best = rank(metrics), step, {key: value.clone() for key, value in model.state_dict().items()}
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
    counts = torch.zeros(3)
    for row in data["train"]:
        labels = row["labels"]
        counts += torch.bincount(labels[labels != 255], minlength=3)
    weights = (1 / counts.clamp_min(1))
    weights /= weights.mean()
    candidates = []
    for rate in (0.001, 0.0003):
        model, step, curve = train(data, rate, weights)
        candidates.append((rank(measure(model, data["validation"], weights)), rate, step, model, curve))
    _, rate, step, model, _ = max(candidates, key=lambda item: item[0])
    validation = measure(model, data["validation"], weights)
    test = measure(model, data["test"], weights)
    torch.save({"weights": model.state_dict(), "classes": ["background", "upright", "tilted"],
                "image_size": [256, 256], "acceptance_probability": 0.95}, args.output / "source-dense.pt")
    result = {
        "architecture": "baseline U-Net plus dilated 2/4/8 and pooled global context at quarter resolution",
        "input": "public RGB only, front/left_wrist processed separately",
        "metric_scope": "visible instances with >=6 labeled pixels; GT masks used only for offline scoring",
        "selected_learning_rate": rate, "selected_step": step,
        "train_class_pixels": counts.tolist(), "validation": validation, "test": test,
        "eligible_for_observation_probe": all(
            score["false_upright"] == 0 and score["tilted_total"] > 0
            and score["accepted_upright"] >= score["upright_total"] / 2
            for score in (validation, test)),
        "candidates": [{"learning_rate": item[1], "step": item[2], "curve": item[4]} for item in candidates],
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("candidates", "validation", "test")}), flush=True)


if __name__ == "__main__":
    main()
