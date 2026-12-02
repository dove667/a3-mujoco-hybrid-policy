"""Fine-tune the full scene head on larger seed-isolated public-image data."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from target_scene_model import make_model
from train_target_scene import digest, load_data, loss_value, measure


def train(data, initial, rate, output, steps):
    output.mkdir()
    torch.manual_seed(2711273001)
    model = make_model()
    model.load_state_dict(initial, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    bank = data["train"]
    counts = Counter(row["task"] for row in bank["rows"])
    weights = torch.tensor([1 / counts[row["task"]] for row in bank["rows"]])
    generator = torch.Generator().manual_seed(2711273002)
    best, curve = None, []
    began = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        indices = torch.multinomial(weights, 32, replacement=True, generator=generator)
        gain = .85 + .3 * torch.rand((32, 1, 1, 1), generator=generator)
        contrast = .9 + .2 * torch.rand((32, 1, 1, 1), generator=generator)
        images = ((bank["images"][indices] - .5) * contrast + .5) * gain
        labels = {key: value[indices] for key, value in bank["labels"].items()}
        loss = loss_value(model(images.clamp(0, 1)), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100:
            continue
        validation = measure(model, data["validation"])
        row = {"step": step, "train_loss": float(loss.detach()),
               "validation_score": validation["selection_score"],
               "validation_macro": validation["macro"],
               "validation_prefill_count_mae": validation["prefill_count_mae"],
               "wall_seconds": time.monotonic() - began}
        curve.append(row)
        if best is None or validation["selection_score"] < best["validation"]["selection_score"]:
            best = {"step": step, "validation": validation}
            torch.save({"weights": model.state_dict(), "step": step,
                        "learning_rate": rate, "instruction": "Fill in the box"},
                       output / "selected.pt")
        (output / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
        print(json.dumps({"rate": rate, **row}), flush=True)
    (output / "selection.json").write_text(json.dumps(best, indent=2) + "\n")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior training output")
    args.output.mkdir()
    torch.set_num_threads(4)
    data = load_data(args.dataset)
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"]
    # Strict loading preserves the learned output head, unlike capacity-head initialization.
    original = make_model()
    original.load_state_dict(initial, strict=True)
    selections = {
        rate: train(data, initial, rate, args.output / ("lr" + str(rate)), args.steps)
        for rate in (.0001, .0003)
    }
    selected_rate = min(selections, key=lambda rate: selections[rate]["validation"]["selection_score"])
    selected = args.output / ("lr" + str(selected_rate)) / "selected.pt"
    model = make_model()
    model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["weights"])
    result = {
        "status": "complete", "instruction": "Fill in the box",
        "actor_changed": False, "training_device": "server CPU,4threads",
        "steps_each": args.steps, "batch_size": 32, "rates": list(selections),
        "selected_rate": selected_rate, "selected_checkpoint": str(selected),
        "selected_sha256": digest(selected), "initialization_sha256": digest(args.checkpoint),
        "split_counts": {split: len(bank["rows"]) for split, bank in data.items()},
        "split_seeds": {split: sorted({row["seed"] for row in bank["rows"]})
                        for split, bank in data.items()},
        "validation_selections": selections,
        "selected_test": measure(model, data["test"]),
        "original_r1_on_new_test": measure(original, data["test"]),
        "native_evaluation_samples_added": 0,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "complete", "selected_rate": selected_rate,
                      "test_macro": result["selected_test"]["macro"],
                      "original_test_macro": result["original_r1_on_new_test"]["macro"]}), flush=True)


if __name__ == "__main__":
    main()
