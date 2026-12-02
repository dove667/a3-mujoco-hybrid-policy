"""Controlled CPU fine-tuning of source occupancy with small RGB translations."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import cv2
import torch
from balanced_occupancy_loss import balanced_presence_loss
from torch.nn import functional as F
from train_balanced_occupancy import assess
from train_source_occupancy import load_data
from wide_occupancy_model import ARCHITECTURE, make_model


def translate_images(images, offsets, padding=2):
    """Translate paired full views; source-grid occupancy labels stay unchanged."""
    if images.ndim != 4 or images.shape[1] != 6 or offsets.shape != (len(images), 2):
        raise ValueError("Require N pairedRGB images and N integer XY offsets")
    if offsets.dtype != torch.long or torch.any(offsets.abs() > padding):
        raise ValueError("Offsets must fit declared reflection padding")
    height, width = images.shape[-2:]
    padded = F.pad(images, (padding,) * 4, mode="reflect")
    return torch.stack(
        [
            padded[
                i,
                :,
                padding - int(dy) : padding - int(dy) + height,
                padding - int(dx) : padding - int(dx) + width,
            ]
            for i, (dx, dy) in enumerate(offsets)
        ]
    )


def rank(result):
    return result["balanced_bce"], result["false_present"]


def train_condition(data, initial, rate, translation, output, steps):
    torch.manual_seed(26112731)
    model = make_model()
    model.load_state_dict(initial["weights"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    sampler = torch.Generator().manual_seed(26112732)
    augmenter = torch.Generator().manual_seed(26112733)
    images, labels, rows = data["train"]
    best_score = assess(model, data["validation"])
    best_weights, best_step = copy.deepcopy(model.state_dict()), 0
    curve, start = [], time.monotonic()
    label = f"shift{translation}-lr{rate}"
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(rows), (32,), generator=sampler)
        brightness = 0.8 + 0.4 * torch.rand((32, 1, 1, 1), generator=sampler)
        batch = images[indices]
        if translation:
            offsets = torch.randint(
                -translation, translation + 1, (32, 2), generator=augmenter
            )
            batch = translate_images(batch, offsets, translation)
        loss = balanced_presence_loss(
            model((batch * brightness).clamp(0, 1)), labels[indices]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = assess(model, data["validation"])
            if rank(validation) < rank(best_score):
                best_score, best_weights, best_step = (
                    validation,
                    copy.deepcopy(model.state_dict()),
                    step,
                )
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "validation_balanced_bce": validation["balanced_bce"],
                "validation_false_present": validation["false_present"],
                "safe_single_windows": validation["windows"]["1@0.95"],
                "elapsed_seconds": time.monotonic() - start,
            }
            curve.append(row)
            print(json.dumps({"condition": label, **row}), flush=True)
    path = output / (label + ".pt")
    torch.save(
        {
            **initial,
            "architecture": ARCHITECTURE,
            "weights": best_weights,
            "step": best_step,
            "rate": rate,
            "batch": 32,
            "augmentation_translation_pixels": translation,
            "loss_mode": "per-image-class-balance",
        },
        path,
    )
    result = {
        "name": label,
        "path": str(path),
        "best_step": best_step,
        "rate": rate,
        "translation": translation,
        "validation": best_score,
        "curve": curve,
    }
    (output / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", type=Path)
    args = parser.parse_args()
    lane = args.lane.resolve()
    plan = json.loads((lane / "plan.json").read_text())
    output = lane / "model"
    output.mkdir()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    data = load_data([Path(p) for p in plan["datasets"]])
    initial = torch.load(plan["initialization"], map_location="cpu", weights_only=True)
    if initial["architecture"] != ARCHITECTURE:
        raise ValueError("Warm-start architecture changed")
    parent = make_model()
    parent.load_state_dict(initial["weights"], strict=True)
    candidates = [
        {
            "name": "parent",
            "path": plan["initialization"],
            "best_step": 0,
            "validation": assess(parent, data["validation"]),
        }
    ]
    for translation in plan["translation_pixels"]:
        for rate in plan["learning_rates"]:
            candidates.append(
                train_condition(data, initial, rate, translation, output, plan["steps"])
            )
    selected = min(
        candidates, key=lambda c: (*rank(c["validation"]), c["name"] != "parent")
    )
    os.link(selected["path"], output / "selected.pt")
    chosen = make_model()
    chosen.load_state_dict(
        torch.load(output / "selected.pt", map_location="cpu", weights_only=True)[
            "weights"
        ]
    )
    report = {
        "status": "complete",
        "selected": selected,
        "candidates": candidates,
        "development_test_parent": assess(parent, data["test"]),
        "development_test_selected": assess(chosen, data["test"]),
        "test_scope": "Existing development split already inspected historically; fresh native validation required",
        "benchmark_seeds_used_for_training_or_selection": False,
        "adopted": False,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "selected": selected["name"],
                "validation_balanced_bce": selected["validation"]["balanced_bce"],
                "adopted": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
