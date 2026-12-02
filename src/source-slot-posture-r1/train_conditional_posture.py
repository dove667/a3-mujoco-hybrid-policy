"""Fine-tune shared RGB posture scores using labels on active source objects only."""

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from native_case_closure import digest
from slot_presence_model import make_model
from torch.nn import functional
from train_slot_presence import load_data
from upright_grid_labels import offline_available_upright

ROOT = Path(__file__).resolve().parents[2]
INITIAL = ROOT / "experiments/2026-11-28-source-slot-classifier-r2/model/selected.pt"
ARCHITECTURE = "shared_front_slot_patch_conditional_upright_v1"


def output_guard(output):
    if shutil.disk_usage("/data1").free < 50 * 1024**3:
        raise RuntimeError("Preserve50GiB free")
    if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > 10 * 1024**2:
        raise RuntimeError("Conditional training output exceeds10MiB ceiling")


def load_conditional_data():
    data, inputs = load_data()
    expected = {"train": (59700, 3580), "validation": (14880, 920)}
    for split, bank in data.items():
        active = bank["labels"].bool()
        labels = torch.tensor(
            np.stack(
                [
                    offline_available_upright(row["reset_metadata"])
                    for row in bank["rows"]
                ]
            ),
            dtype=torch.float32,
        )
        if torch.any(labels.bool() & ~active):
            raise ValueError("Posture labels outside active source inventory")
        bank["active"] = active
        bank["labels"] = labels
        counts = (
            int((active & labels.bool()).sum()),
            int((active & ~labels.bool()).sum()),
        )
        if counts != expected[split]:
            raise ValueError(f"Conditional inventory changed: {split} {counts}")
    inputs.update(
        {
            INITIAL,
            Path(__file__).resolve(),
            ROOT / "src/source-upright-grid-course-r1/upright_grid_labels.py",
            ROOT / "src/source-slot-patches-r1/train_slot_presence.py",
        }
    )
    return data, inputs


@torch.inference_mode()
def assess(model, bank):
    model.eval()
    logits = torch.cat(
        [model(batch.float() / 255) for batch in bank["images"].split(512)]
    ).reshape(-1, 80)
    positive = bank["active"] & bank["labels"].bool()
    negative = bank["active"] & ~bank["labels"].bool()
    losses = functional.binary_cross_entropy_with_logits(
        logits, bank["labels"], reduction="none"
    )
    probability = logits.sigmoid()
    groups = {}
    for group in sorted({row["group"] for row in bank["rows"]}):
        ids = [i for i, row in enumerate(bank["rows"]) if row["group"] == group]
        predicted = logits[ids] >= 0
        groups[group] = {
            "contexts": len(ids),
            "false_upright": int((predicted & negative[ids]).sum()),
            "false_tilted": int((~predicted & positive[ids]).sum()),
        }
    thresholds = {}
    for threshold in (0.5, 0.85, 0.98):
        selected = (probability >= threshold) & bank["active"]
        true_positive = int((selected & positive).sum())
        false_positive = int((selected & negative).sum())
        thresholds[str(threshold)] = {
            "true_upright": true_positive,
            "false_upright": false_positive,
            "precision": true_positive / max(true_positive + false_positive, 1),
            "upright_recall": true_positive / int(positive.sum()),
        }
    return {
        "balanced_active_bce": float(
            0.5 * (losses[positive].mean() + losses[negative].mean())
        ),
        "active_upright": int(positive.sum()),
        "active_tilted": int(negative.sum()),
        "absent_excluded": int((~bank["active"]).sum()),
        "thresholds": thresholds,
        "groups": groups,
    }, probability.numpy()


def train(data, rate, output):
    torch.manual_seed(26112851)
    model = make_model()
    initial = torch.load(INITIAL, map_location="cpu", weights_only=False)
    model.load_state_dict(initial["weights"])
    # Presence features initialize the new task; the posture output starts afresh.
    model[9].reset_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    bank = data["train"]
    labels = bank["labels"].flatten()
    active = bank["active"].flatten()
    positive = torch.nonzero(active & labels.bool()).flatten()
    negative = torch.nonzero(active & ~labels.bool()).flatten()
    generator = torch.Generator().manual_seed(26112852)
    best, curve = None, []
    for step in range(1, 2001):
        ids = torch.cat(
            [
                pool[torch.randint(len(pool), (128,), generator=generator)]
                for pool in (positive, negative)
            ]
        )
        brightness = 0.8 + 0.4 * torch.rand((256, 1, 1, 1), generator=generator)
        model.train()
        images = (bank["images"][ids].float() / 255 * brightness).clamp(0, 1)
        loss = functional.binary_cross_entropy_with_logits(model(images), labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            metrics, _ = assess(model, data["validation"])
            rank = metrics["balanced_active_bce"]
            if best is None or rank < best[0]:
                best = (
                    rank,
                    step,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                )
            row = {
                "step": step,
                "train_loss": float(loss.detach()),
                "validation": metrics,
            }
            curve.append(row)
            output_guard(output)
            print(json.dumps({"rate": rate, **row}), flush=True)
    model.load_state_dict(best[2])
    validation, probability = assess(model, data["validation"])
    training, _ = assess(model, data["train"])
    checkpoint = output / f"lr{rate}.pt"
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "weights": best[2],
            "rate": rate,
            "step": best[1],
            "input_contract": "Shared public front RGB16x32 patches; learned RGB grid and nominal camera/CAD",
            "output_contract": "Class-balanced upright score conditional on an active source object; absence excluded",
            "initial_presence_sha256": digest(INITIAL),
        },
        checkpoint,
    )
    np.savez_compressed(
        output / f"lr{rate}-validation.npz",
        probability=probability,
        labels=data["validation"]["labels"].numpy(),
        active=data["validation"]["active"].numpy(),
    )
    result = {
        "rate": rate,
        "best_step": best[1],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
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
    if shutil.disk_usage("/data1").free < 51 * 1024**3:
        raise RuntimeError("CPU bounded training requires51GiB; native52GiB unchanged")
    args.output.mkdir()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    plan = {
        "scope": "Conditional source posture, train/validation only; actor unchanged",
        "architecture": ARCHITECTURE,
        "parameters": sum(p.numel() for p in make_model().parameters()),
        "rates": [0.0003, 0.0001],
        "steps_each": 2000,
        "batch_size": 256,
        "initialization": str(INITIAL),
        "backbone": "Fine-tune all shared CNN layers; reset final head",
        "sampling": "128 active upright and128 active tilted patches; absent excluded",
        "augmentation": "Brightness0.8..1.2",
        "selection": "Lowest validation class-balanced active-only BCE",
        "test_RGB_read": False,
        "device": "CPU4threads",
        "output_ceiling_bytes": 10 * 1024**2,
        "adopted": False,
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    data, inputs = load_conditional_data()
    sealed = {str(p): digest(p) for p in inputs}
    (args.output / "inputs.sha256").write_text(
        "".join(sha + "  " + name + "\n" for name, sha in sorted(sealed.items()))
    )
    (args.output / "validation-contexts.json").write_text(
        json.dumps(
            [
                {k: row[k] for k in ("group", "task", "seed")}
                for row in data["validation"]["rows"]
            ],
            indent=2,
        )
        + "\n"
    )
    candidates = [train(data, rate, args.output) for rate in plan["rates"]]
    selected = min(candidates, key=lambda r: r["validation"]["balanced_active_bce"])
    os.link(selected["checkpoint"], args.output / "selected.pt")
    if sealed != {str(p): digest(p) for p in inputs}:
        raise ValueError("Training source inputs changed")
    result = {
        "status": "complete",
        "selected": selected,
        "candidates": candidates,
        "test_RGB_read": False,
        "actor_changed": False,
        "adopted": False,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    output_guard(args.output)
    print(
        json.dumps(
            {"selected_rate": selected["rate"], "validation": selected["validation"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
