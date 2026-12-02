"""Fit mixed reset and rollout RGB target localization with seed-separated validation."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from target_origin_inputs import rgb_inputs, offline_target_origin
from train_target_capacity_rgb_advanced import make_model


def sampling_weights(rows):
    """Give each trajectory equal mass despite differing recorded lengths."""
    counts = Counter(row["case"] for row in rows)
    return torch.tensor([1 / counts[row["case"]] for row in rows], dtype=torch.float32)


def read_bank(root, motion, mode):
    source = root / ("samples.jsonl" if motion else "episodes.jsonl")
    banks = {}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if motion:
            if not row["task"].startswith("2x10"):
                continue
            label = row["offline_labels"]["target_xyz"][:2]
            key = row["case"]
        else:
            if row["status"] != "complete" or row["offline_labels"]["capacity"] != 20:
                continue
            label = offline_target_origin(row["reset_metadata"])
            key = row["group"] + ":" + str(row["seed"])
        images = {}
        for camera in ("front", "left_wrist"):
            item = row["images"][camera]
            path = Path(item["path"]) if motion else root / item["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed RGB input: {path}")
            images[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        banks.setdefault(row["split"], []).append((rgb_inputs(images, mode), label,
            {"case": key, "seed": row["seed"], "phase": row.get("executed_phase")}))
    result = {}
    for split, rows in banks.items():
        result[split] = (torch.stack([x[0] for x in rows]),
                         torch.tensor(np.asarray([x[1] for x in rows]), dtype=torch.float32),
                         [x[2] for x in rows])
    return result


@torch.inference_mode()
def measure(model, bank, center, scale):
    model.eval()
    images, labels, rows = bank
    predictions = torch.cat([model(chunk) for chunk in images.split(32)]) * scale + center
    error = torch.linalg.vector_norm(predictions - labels, dim=1) * 1000
    weights = sampling_weights(rows)
    return {"mean_mm": float(error.mean()), "p95_mm": float(torch.quantile(error, .95)),
            "case_balanced_mean_mm": float((error * weights).sum() / weights.sum()),
            "frames": len(rows), "cases": len({x["case"] for x in rows})}


def assert_seed_splits(banks):
    seen = {}
    for bank in banks.values():
        for split, (_, _, rows) in bank.items():
            for row in rows:
                seed = row["seed"]
                if seed in seen and seen[seed] != split:
                    raise ValueError(f"Seed crosses splits: {seed}")
                seen[seed] = split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reset", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    saved = torch.load(args.initial, map_location="cpu", weights_only=True)
    center, scale = torch.tensor(saved["center"]), float(saved["scale"])
    banks = {"reset": read_bank(args.reset, False, saved["input_mode"]),
             "motion": read_bank(args.motion, True, saved["input_mode"])}
    assert_seed_splits(banks)
    def evaluate(model, split):
        return {name: measure(model, bank[split], center, scale) for name, bank in banks.items()}
    with torch.random.fork_rng(devices=[]):
        base = make_model().eval()
    base.load_state_dict(saved["weights"], strict=True)
    baseline = {split: evaluate(base, split) for split in ("validation", "test")}
    summaries = []
    for rate in (.0001, .0003):
        torch.manual_seed(26112631)
        model = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
        generator = torch.Generator().manual_seed(26112632)
        best, curve = None, []
        weights = {name: sampling_weights(bank["train"][2]) for name, bank in banks.items()}
        for step in range(1, args.steps + 1):
            images, labels = [], []
            for name, bank in banks.items():
                pixels, truth, _ = bank["train"]
                indices = torch.multinomial(weights[name], 16, replacement=True, generator=generator)
                images.append(pixels[indices])
                labels.append(truth[indices])
            pixels, truth = torch.cat(images), torch.cat(labels)
            brightness = .8 + .4 * torch.rand((32, 1, 1, 1), generator=generator)
            model.train()
            loss = F.smooth_l1_loss(model((pixels * brightness).clamp(0, 1)), (truth - center) / scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 200 == 0:
                validation = evaluate(model, "validation")
                rank = sum(x["case_balanced_mean_mm"] for x in validation.values()) / 2
                curve.append({"step": step, "loss": float(loss.detach()), "validation": validation,
                              "selection_score_mm": rank})
                if best is None or rank < best[0]:
                    best = rank, step, copy.deepcopy(model.state_dict())
        model.load_state_dict(best[2])
        checkpoint = args.output / f"lr{rate}.pt"
        torch.save({"weights": best[2], "center": saved["center"], "scale": scale,
                    "input_mode": saved["input_mode"], "learning_rate": rate, "selected_step": best[1],
                    "training": "50% reset + 50% motion RGB, case-balanced, public RGB inputs"}, checkpoint)
        summaries.append({"rate": rate, "selected_step": best[1], "rank": best[0],
                          "checkpoint": str(checkpoint), "curve": curve})
        print(json.dumps({"rate": rate, "rank": best[0], "selected_step": best[1]}), flush=True)
    selected = min(summaries, key=lambda x: x["rank"])
    chosen = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
    base.load_state_dict(chosen["weights"], strict=True)
    torch.save(chosen, args.output / "selected.pt")
    report = {"baseline": baseline, "conditions": summaries, "selected": selected["checkpoint"],
              "selected_validation": evaluate(base, "validation"), "selected_test": evaluate(base, "test"),
              "scope": "Offline localization; motion test has no >5mm true box shifts, so moved-box generalization remains untested"}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_test": report["selected_test"]}), flush=True)


if __name__ == "__main__":
    main()
