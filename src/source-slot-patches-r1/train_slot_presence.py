"""Train shared local source vision from public RGB and frozen learned grid endpoints."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from balanced_occupancy_loss import balanced_presence_loss
from grid_runtime import SourceGridReader
from native_case_closure import digest
from occupancy_labels import offline_source_mask
from slot_presence_model import ARCHITECTURE, make_model
from source_slot_patches import SourceSlotSampler
from torch.nn import functional

ROOT = Path(__file__).resolve().parents[2]


def load_data():
    source = ROOT / "experiments/2026-11-28-source-plan-calibration-r1/plan.json"
    grid_path = (
        ROOT / "experiments/2026-11-25-source-grid-training-r1/model/selected.pt"
    )
    reader = SourceGridReader(grid_path)
    sampler = SourceSlotSampler(
        load_config(resource_root() / "configs/cookie_batch.yaml")
    )
    inputs = {
        source,
        grid_path,
        Path(__file__).resolve(),
        Path(__file__).with_name("source_slot_patches.py"),
        Path(__file__).with_name("slot_presence_model.py"),
    }
    for folder in (
        "source-grid-course-r1",
        "source-origin-course-r2",
        "source-occupancy-course-r1",
    ):
        inputs.update((ROOT / "src" / folder).glob("*.py"))
    inputs.update(
        {
            ROOT / "src/hybrid-baseline-r3/train_target_capacity_rgb_advanced.py",
            ROOT / "src/source-occupancy-course-r2/balanced_occupancy_loss.py",
            ROOT / "checks/native_case_closure.py",
        }
    )
    banks = {}
    for root in map(Path, json.loads(source.read_text())["datasets"]):
        index = root / "episodes.jsonl"
        inputs.add(index)
        for row in map(json.loads, index.read_text().splitlines()):
            if row["split"] not in ("train", "validation") or row["profile"] != "basic":
                continue
            if row["status"] != "complete":
                raise ValueError("Incomplete selected context")
            images = {}
            for camera in ("front", "left_wrist"):
                item = row["images"][camera]
                path = root / item["path"]
                if digest(path) != item["sha256"]:
                    raise ValueError("Source RGB changed")
                inputs.add(path)
                images[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            endpoints = reader.read(
                {f"observation.images.{k}": v for k, v in images.items()}
            )
            patches, valid, _ = sampler.sample(images["front"], endpoints)
            bank = banks.setdefault(row["split"], [])
            bank.append(
                (patches, offline_source_mask(row["reset_metadata"]), row, valid)
            )
    data = {}
    for split, rows in banks.items():
        patches = np.stack([r[0] for r in rows]).transpose(0, 1, 4, 2, 3).copy()
        data[split] = {
            "images": torch.from_numpy(patches).reshape(-1, 3, 16, 32),
            "labels": torch.tensor(np.stack([r[1] for r in rows]), dtype=torch.float32),
            "rows": [r[2] for r in rows],
            "crop_validity": np.stack([r[3] for r in rows]),
        }
    if len(data["train"]["rows"]) != 1120 or len(data["validation"]["rows"]) != 280:
        raise ValueError("Expected all-basic1120 train/280 validation")
    if {r["seed"] for r in data["train"]["rows"]} & {
        r["seed"] for r in data["validation"]["rows"]
    }:
        raise ValueError("Global seed overlap")
    return data, inputs


@torch.inference_mode()
def assess(model, bank):
    model.eval()
    logits = torch.cat(
        [model(batch.float() / 255) for batch in bank["images"].split(512)]
    ).reshape(-1, 80)
    labels = bank["labels"]
    loss = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    positive = labels.bool()
    balanced = 0.5 * (loss[positive].mean() + loss[~positive].mean())
    predicted = logits >= 0
    groups = {}
    for group in sorted({r["group"] for r in bank["rows"]}):
        ids = [i for i, r in enumerate(bank["rows"]) if r["group"] == group]
        groups[group] = {
            "contexts": len(ids),
            "exact_masks": int((predicted[ids] == positive[ids]).all(1).sum()),
            "false_present": int((predicted[ids] & ~positive[ids]).sum()),
            "false_empty": int((~predicted[ids] & positive[ids]).sum()),
        }
    metrics = {
        "global_class_balanced_bce": float(balanced),
        "per_image_balanced_bce": float(balanced_presence_loss(logits, labels)),
        "exact_masks": int((predicted == positive).all(1).sum()),
        "groups": groups,
    }
    return metrics, logits.sigmoid().numpy()


def train(data, rate, output):
    torch.manual_seed(26112841)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    generator = torch.Generator().manual_seed(26112842)
    images = data["train"]["images"]
    labels = data["train"]["labels"].flatten()
    positive = torch.nonzero(labels == 1).flatten()
    negative = torch.nonzero(labels == 0).flatten()
    curve, best = [], None
    for step in range(1, 2001):
        ids = torch.cat(
            [
                indices[torch.randint(len(indices), (128,), generator=generator)]
                for indices in (positive, negative)
            ]
        )
        brightness = 0.8 + 0.4 * torch.rand((256, 1, 1, 1), generator=generator)
        model.train()
        loss = functional.binary_cross_entropy_with_logits(
            model((images[ids].float() / 255 * brightness).clamp(0, 1)), labels[ids]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            metrics, _ = assess(model, data["validation"])
            rank = metrics["global_class_balanced_bce"]
            if best is None or rank < best[0]:
                best = (
                    rank,
                    step,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                )
            curve.append(
                {"step": step, "loss": float(loss.detach()), "validation": metrics}
            )
            print(json.dumps({"rate": rate, **curve[-1]}), flush=True)
    model.load_state_dict(best[2])
    validation, probability = assess(model, data["validation"])
    training, _ = assess(model, data["train"])
    path = output / f"lr{rate}.pt"
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "weights": best[2],
            "rate": rate,
            "step": best[1],
            "input_contract": "Shared public front RGB16x32 source-relative patches, learned grid endpoints and nominal camera/CAD",
            "output_contract": "One presence logit per patch, no slot/task index",
        },
        path,
    )
    np.savez_compressed(
        output / f"lr{rate}-validation.npz",
        probability=probability,
        mask=data["validation"]["labels"].numpy(),
    )
    result = {
        "rate": rate,
        "best_step": best[1],
        "checkpoint": str(path),
        "validation": validation,
        "training": training,
        "curve": curve,
    }
    (output / f"lr{rate}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    data, inputs = load_data()
    (args.output / "inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(inputs))
    )
    (args.output / "validation-contexts.json").write_text(
        json.dumps(
            [
                {k: r[k] for k in ("group", "task", "seed")}
                for r in data["validation"]["rows"]
            ],
            indent=2,
        )
        + "\n"
    )
    plan = {
        "scope": "Shared local classifier, all-basic14 source groups; validation selection only",
        "architecture": ARCHITECTURE,
        "parameters": sum(p.numel() for p in make_model().parameters()),
        "splits": {k: len(v["rows"]) for k, v in data.items()},
        "rates": [0.001, 0.0003],
        "steps_each": 2000,
        "batch_patches": 256,
        "positive_negative_per_batch": [128, 128],
        "augmentation": "Brightness0.8..1.2 only",
        "test_read": False,
        "device": "CPU4threads",
        "query_geometry": "Frozen RGB grid model and nominal public camera/CAD, never object truth",
        "actor_changed": False,
        "adopted": False,
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    candidates = [train(data, rate, args.output) for rate in plan["rates"]]
    selected = min(
        candidates, key=lambda r: r["validation"]["global_class_balanced_bce"]
    )
    os.link(selected["checkpoint"], args.output / "selected.pt")
    result = {
        "status": "complete",
        "selected": selected,
        "candidates": candidates,
        "test_read": False,
        "actor_changed": False,
        "adopted": False,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"selected_rate": selected["rate"], "validation": selected["validation"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
