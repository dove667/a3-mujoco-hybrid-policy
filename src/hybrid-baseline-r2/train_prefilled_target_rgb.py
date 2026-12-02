"""Train a front RGB classifier for empty, left-filled, and right-filled targets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from fit_source import make_model


PROFILES = ("basic", "medium", "advanced")
LEARNING_RATES = (0.0003, 0.001)


def target_crop(front):
    height, width = front.shape[:2]
    target_region = front[round(height * 0.43):round(height * 0.72),
                          round(width * 0.12):round(width * 0.44)]
    return cv2.resize(target_region, (64, 64), interpolation=cv2.INTER_AREA)


def batch_tensor(frames):
    crops = np.stack([target_crop(frame) for frame in frames])
    return torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255


def read_split(directory, split):
    images, rows = [], []
    for profile in PROFILES:
        path = directory / f"{split}-{profile}"
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            frames = archive["front"]
        metadata = json.loads(path.with_suffix(".json").read_text())
        if len(frames) != len(metadata):
            raise ValueError(f"Frame and label counts differ for {path}")
        images.extend(frames)
        rows.extend(metadata)
    seeds = {row["seed"] for row in rows}
    if len(seeds) != len(rows):
        raise ValueError(f"Duplicate seed in {split}")
    return batch_tensor(images), torch.tensor([row["occupied_column"] for row in rows]), rows


def fit(images, labels, rate):
    torch.manual_seed(51397)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for _ in range(30):
        for indices in torch.randperm(len(labels)).split(24):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images[indices]), labels[indices])
            loss.backward()
            optimizer.step()
    return model.eval()


def report(model, images, rows):
    with torch.inference_mode():
        predictions = model(images).softmax(dim=-1)
    return [
        {**row, "predicted": int(distribution.argmax()), "p_empty_left_right": distribution.tolist()}
        for row, distribution in zip(rows, predictions, strict=True)
    ]


def accuracy(rows):
    return sum(row["predicted"] == row["occupied_column"] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train_x, train_y, train_rows = read_split(args.dataset, "train")
    test_x, _, test_rows = read_split(args.dataset, "test")
    if {row["seed"] for row in train_rows} & {row["seed"] for row in test_rows}:
        raise ValueError("Training and test data share a seed")

    # Select the rate using a reproducible, stratified portion of the training data.
    validation = torch.zeros(len(train_rows), dtype=torch.bool)
    for profile in PROFILES:
        for label in (0, 1, 2):
            group = [i for i, row in enumerate(train_rows)
                     if row["profile"] == profile and row["occupied_column"] == label]
            validation[group[::5]] = True
    val_rows = [train_rows[i] for i in validation.nonzero().flatten().tolist()]

    comparisons = []
    for rate in LEARNING_RATES:
        model = fit(train_x[~validation], train_y[~validation], rate)
        results = report(model, train_x[validation], val_rows)
        comparisons.append({"learning_rate": rate, "correct": accuracy(results), "total": len(results)})

    selected = max(comparisons, key=lambda row: row["correct"])["learning_rate"]
    model = fit(train_x, train_y, selected)
    test = report(model, test_x, test_rows)
    with args.output.with_suffix(".pt").open("xb") as weights:
        torch.save(model.state_dict(), weights)
    with args.output.with_suffix(".json").open("x") as artifact:
        json.dump({"train": len(train_rows), "validation": comparisons, "selected_learning_rate": selected,
                   "test": {"correct": accuracy(test), "total": len(test), "cases": test}},
                  artifact, indent=2)
        artifact.write("\n")


if __name__ == "__main__":
    main()
