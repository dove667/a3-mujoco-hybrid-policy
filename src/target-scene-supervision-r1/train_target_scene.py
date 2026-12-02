"""Train public RGB target hypotheses with seed-isolated offline supervision."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from target_scene_labels import offline_target_labels
from target_scene_model import SCALE, make_model, public_rgb_tensor, unpack_prediction


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(root):
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    plan = json.loads((root / "plan.json").read_text())
    if len(rows) != plan["expected"] or any(r["status"] != "complete" for r in rows):
        raise ValueError("Require all declared complete dataset receipts")
    seed_splits, image_splits, banks = {}, {}, {}
    for row in rows:
        prior = seed_splits.setdefault(row["seed"], row["split"])
        if prior != row["split"]:
            raise ValueError("Seed appears in multiple splits")
        observation = {}
        for camera in ("front", "left_wrist"):
            item = row["images"][camera]
            path = root / item["path"]
            actual = digest(path)
            if actual != item["sha256"]:
                raise ValueError("Public image changed")
            previous = image_splits.setdefault(actual, row["split"])
            if previous != row["split"]:
                raise ValueError("Identical image appears across splits")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Unreadable public image")
            observation["observation.images." + camera] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        banks.setdefault(row["split"], []).append(
            (public_rgb_tensor(observation), offline_target_labels(row), row)
        )
    result = {}
    for split, entries in banks.items():
        result[split] = {
            "images": torch.stack([r[0] for r in entries]),
            "labels": {
                key: torch.from_numpy(np.stack([r[1][key] for r in entries]))
                for key in entries[0][1]
            },
            "rows": [r[2] for r in entries],
        }
    if set(result) != {"train", "validation", "test"}:
        raise ValueError("Missing held-out seed split")
    return result


def loss_value(output, labels):
    count, instances = unpack_prediction(output)
    present = labels["present"]
    denominator = present.sum().clamp_min(1)
    center = F.smooth_l1_loss(instances[:, :, :2], labels["center"], reduction="none")
    yaw = F.mse_loss(instances[:, :, 2:4], labels["yaw"], reduction="none")
    quota = F.cross_entropy(instances[:, :, 24:27].reshape(-1, 3),
                            labels["quota"].flatten(), reduction="none").reshape(-1, 2)
    valid = labels["valid_slots"]
    occupancy = F.binary_cross_entropy_with_logits(
        instances[:, :, 4:24], labels["occupied"],
        pos_weight=torch.tensor(5.), reduction="none",
    )
    return (
        F.cross_entropy(count, labels["count"])
        + 20 * (center.sum(-1) * present).sum() / denominator
        + (yaw.sum(-1) * present).sum() / denominator
        + (quota * present).sum() / denominator
        + 2 * (occupancy * valid).sum() / valid.sum().clamp_min(1)
    )


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    output = torch.cat([model(chunk) for chunk in bank["images"].split(32)])
    count, instances = unpack_prediction(output)
    labels = bank["labels"]
    errors = torch.linalg.vector_norm(
        instances[:, :, :2] - labels["center"], dim=-1
    ) * SCALE * 1000
    angle = .5 * torch.atan2(instances[:, :, 3], instances[:, :, 2])
    actual = .5 * torch.atan2(labels["yaw"][:, :, 1], labels["yaw"][:, :, 0])
    angle_error = torch.abs((angle - actual + np.pi / 2) % np.pi - np.pi / 2) * 180 / np.pi
    occupied = (instances[:, :, 4:24].sigmoid() >= .5) * labels["valid_slots"]
    quotas = instances[:, :, 24:27].argmax(-1)
    cases = []
    for i, row in enumerate(bank["rows"]):
        present = labels["present"][i].bool()
        cases.append({
            "task": row["task"], "profile": row["profile"], "seed": row["seed"],
            "count_correct": bool(count[i].argmax() == labels["count"][i]),
            "expected_instances": int(labels["count"][i]) + 1,
            "predicted_instances": int(count[i].argmax()) + 1,
            "center_errors_mm": errors[i][present].tolist(),
            "yaw_errors_deg_mod_pi": angle_error[i][present].tolist(),
            "quota_correct": bool(torch.all(quotas[i][present] == labels["quota"][i][present])),
            "initial_count_errors": (
                occupied[i].sum(-1) - labels["occupied"][i].sum(-1)
            )[present].abs().tolist(),
        })
    tasks = sorted({r["task"] for r in cases})
    task_scores = {}
    for task in tasks:
        selected = [r for r in cases if r["task"] == task]
        task_scores[task] = {
            "center_mean_mm": float(np.mean([x for r in selected for x in r["center_errors_mm"]])),
            "yaw_mean_deg": float(np.mean([x for r in selected for x in r["yaw_errors_deg_mod_pi"]])),
            "count_error_rate": float(np.mean([not r["count_correct"] for r in selected])),
            "quota_error_rate": float(np.mean([not r["quota_correct"] for r in selected])),
            "occupied_count_mae": float(np.mean([x for r in selected for x in r["initial_count_errors"]])),
        }
    macro = {key: float(np.mean([r[key] for r in task_scores.values()]))
             for key in next(iter(task_scores.values()))}
    prefill = [task_scores[t]["occupied_count_mae"] for t in ("prefilled", "variable-prefill")]
    rank = (macro["center_mean_mm"] + .3 * macro["yaw_mean_deg"]
            + 10 * macro["count_error_rate"] + 5 * macro["quota_error_rate"]
            + 3 * np.mean(prefill))
    return {
        "total": len(cases), "count_correct": sum(r["count_correct"] for r in cases),
        "macro": macro, "prefill_count_mae": float(np.mean(prefill)),
        "selection_score": float(rank), "by_task": task_scores, "cases": cases,
    }


def train(data, rate, checkpoint, output, steps):
    output.mkdir()
    torch.manual_seed(27112701)
    model = make_model()
    prior = torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
    model.load_state_dict({k: v for k, v in prior.items() if not k.startswith("10.")}, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    train_bank = data["train"]
    task_counts = Counter(r["task"] for r in train_bank["rows"])
    weights = torch.tensor([1 / task_counts[r["task"]] for r in train_bank["rows"]])
    generator = torch.Generator().manual_seed(27112702)
    curve, best = [], None
    began = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        indices = torch.multinomial(weights, 32, replacement=True, generator=generator)
        images = train_bank["images"][indices]
        labels = {k: v[indices] for k, v in train_bank["labels"].items()}
        gain = .85 + .3 * torch.rand((32, 1, 1, 1), generator=generator)
        contrast = .9 + .2 * torch.rand((32, 1, 1, 1), generator=generator)
        images = ((images - .5) * contrast + .5) * gain
        loss = loss_value(model(images.clamp(0, 1)), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = measure(model, data["validation"])
            curve.append({
                "step": step, "train_loss": float(loss.detach()),
                "validation_score": validation["selection_score"],
                "validation_macro": validation["macro"],
                "validation_prefill_count_mae": validation["prefill_count_mae"],
                "wall_seconds": time.monotonic() - began,
            })
            if best is None or validation["selection_score"] < best["validation"]["selection_score"]:
                best = {"step": step, "validation": validation}
                torch.save({"weights": model.state_dict(), "step": step,
                            "learning_rate": rate, "instruction": "Fill in the box"},
                           output / "selected.pt")
            (output / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
            print(json.dumps({"learning_rate": rate, **curve[-1]}), flush=True)
    (output / "selection.json").write_text(json.dumps(best, indent=2) + "\n")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        raise FileExistsError("Preserve completed training")
    torch.set_num_threads(4)
    data = load_data(args.dataset)
    selections = {}
    for rate in (.0003, .001):
        selections[rate] = train(data, rate, args.checkpoint,
                                 args.output / ("lr" + str(rate)), args.steps)
    selected_rate = min(selections, key=lambda r: selections[r]["validation"]["selection_score"])
    selected = args.output / ("lr" + str(selected_rate)) / "selected.pt"
    model = make_model()
    model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["weights"])
    summary = {
        "status": "complete", "instruction": "Fill in the box", "actor_changed": False,
        "training_device": "server CPU", "training_threads": 4, "steps_each": args.steps,
        "rates": list(selections), "selected_rate": selected_rate,
        "selected_checkpoint": str(selected), "selected_sha256": digest(selected),
        "initialization_sha256": digest(args.checkpoint),
        "split_counts": {s: len(b["rows"]) for s, b in data.items()},
        "split_seeds": {s: sorted({r["seed"] for r in b["rows"]}) for s, b in data.items()},
        "validation_selections": selections,
        "selected_test": measure(model, data["test"]),
        "new_native_evaluation_samples": 0,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": "complete", "selected_rate": selected_rate,
                      "test_macro": summary["selected_test"]["macro"]}), flush=True)


if __name__ == "__main__":
    main()
