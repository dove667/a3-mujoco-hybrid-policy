"""Compare two learning rates for higher-resolution source vision, validation only."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from balanced_occupancy_loss import balanced_presence_loss
from high_resolution_occupancy import ARCHITECTURE, make_model, rgb_inputs
from native_case_closure import digest
from occupancy_labels import offline_source_mask

ROOT = Path(__file__).resolve().parents[2]


def load_banks(roots):
    banks, inputs = {}, set()
    for root in roots:
        index = root / "episodes.jsonl"
        inputs.add(index)
        for row in map(json.loads, index.read_text().splitlines()):
            if row["split"] not in ("train", "validation"):
                continue
            if row["status"] != "complete":
                raise ValueError("Incomplete training/validation context")
            images = {}
            for camera in ("front", "left_wrist"):
                item = row["images"][camera]
                path = root / item["path"]
                if digest(path) != item["sha256"]:
                    raise ValueError("Changed RGB input")
                inputs.add(path)
                images[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            banks.setdefault(row["split"], []).append(
                (
                    rgb_inputs(images),
                    torch.from_numpy(offline_source_mask(row["reset_metadata"])),
                    row,
                )
            )
    data = {
        split: (
            torch.stack([r[0] for r in rows]),
            torch.stack([r[1] for r in rows]),
            [r[2] for r in rows],
        )
        for split, rows in banks.items()
    }
    seeds = {split: {r["seed"] for r in bank[2]} for split, bank in data.items()}
    if (
        len(data["train"][2]) != 1440
        or len(data["validation"][2]) != 360
        or seeds["train"] & seeds["validation"]
    ):
        raise ValueError("Require seed-isolated1440 train/360 validation")
    return data, inputs


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    images, labels, rows = bank
    logits = torch.cat([model(batch).cpu() for batch in images.split(32)])
    truth = labels.cpu()
    prediction = logits >= 0
    target = truth.bool()
    groups = {}
    for group in sorted({r["group"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["group"] == group]
        groups[group] = {
            "contexts": len(ids),
            "exact_masks": int((prediction[ids] == target[ids]).all(1).sum()),
            "false_present": int((prediction[ids] & ~target[ids]).sum()),
            "false_empty": int((~prediction[ids] & target[ids]).sum()),
        }
    metrics = {
        "balanced_bce": float(balanced_presence_loss(logits, truth)),
        "exact_masks": int((prediction == target).all(1).sum()),
        "false_present": int((prediction & ~target).sum()),
        "false_empty": int((~prediction & target).sum()),
        "groups": groups,
    }
    return metrics, logits.sigmoid().numpy()


def train(data, initial, rate, steps, output, device):
    torch.manual_seed(26112801)
    model = make_model()
    current = model.state_dict()
    reused = {
        k: v for k, v in initial.items() if k in current and v.shape == current[k].shape
    }
    model.load_state_dict(reused, strict=False)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    generator = torch.Generator().manual_seed(26112802)
    images, labels, rows = data["train"]
    best, curve = None, []
    started = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        ids = torch.randint(len(rows), (32,), generator=generator).to(device)
        brightness = (0.8 + 0.4 * torch.rand((32, 1, 1, 1), generator=generator)).to(
            device
        )
        loss = balanced_presence_loss(
            model((images[ids] * brightness).clamp(0, 1)), labels[ids]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            metrics, _ = measure(model, data["validation"])
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "validation": metrics,
                "elapsed_seconds": time.monotonic() - started,
            }
            curve.append(row)
            rank = (metrics["balanced_bce"], metrics["false_present"])
            if best is None or rank < best[0]:
                best = (
                    rank,
                    step,
                    {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                )
            print(json.dumps({"rate": rate, **row}), flush=True)
    model.load_state_dict(best[2])
    validation, probability = measure(model, data["validation"])
    training, _ = measure(model, data["train"])
    checkpoint = output / f"lr{rate}-batch32.pt"
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "weights": best[2],
            "step": best[1],
            "rate": rate,
            "batch": 32,
            "input_contract": "Public front+left wrist native256 RGB, resize256x192",
            "output_contract": "80 column-major source presence logits",
            "reused_parameter_keys": list(reused),
        },
        checkpoint,
    )
    np.savez_compressed(
        output / f"lr{rate}-validation.npz",
        probability=probability,
        mask=data["validation"][1].cpu().numpy(),
    )
    result = {
        "rate": rate,
        "best_step": best[1],
        "checkpoint": str(checkpoint),
        "validation": validation,
        "training": training,
        "curve": curve,
    }
    (output / f"lr{rate}.json").write_text(json.dumps(result, indent=2) + "\n")
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    if args.steps < 100 or args.steps % 100:
        raise ValueError("Steps must be a positive multiple of100")
    if not os.environ.get("A3_GPU_LEASE_FD") or not torch.cuda.is_available():
        raise ValueError("Require registered shared GPU lease and CUDA")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    data, inputs = load_banks(args.data)
    for split, bank in data.items():
        images, labels, rows = bank
        data[split] = images.cuda(), labels.cuda(), rows
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
        "weights"
    ]
    inputs.update(
        {
            Path(__file__).resolve(),
            Path(__file__).with_name("high_resolution_occupancy.py"),
            args.checkpoint,
            ROOT / "src/source-occupancy-course-r2/balanced_occupancy_loss.py",
            ROOT / "src/source-occupancy-course-r1/occupancy_labels.py",
            ROOT / "checks/native_case_closure.py",
        }
    )
    (args.output / "inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(inputs))
    )
    plan = {
        "architecture": ARCHITECTURE,
        "rates": [0.001, 0.0003],
        "batch": 32,
        "steps_each": args.steps,
        "splits": {k: len(v[2]) for k, v in data.items()},
        "test_read": False,
        "selection": "Validation balanced BCE then false presence, unchanged loss/brightness range",
        "parameter_count": sum(p.numel() for p in make_model().parameters()),
        "gpu_uuid": os.environ["A3_EVAL_GPU_UUID"],
        "parent_checkpoint": str(args.checkpoint),
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (args.output / "validation-contexts.json").write_text(
        json.dumps(
            [
                {k: r[k] for k in ("group", "task", "seed")}
                for r in data["validation"][2]
            ],
            indent=2,
        )
        + "\n"
    )
    candidates = [
        train(data, initial, rate, args.steps, args.output, torch.device("cuda:0"))
        for rate in plan["rates"]
    ]
    selected = min(
        candidates,
        key=lambda r: (
            r["validation"]["balanced_bce"],
            r["validation"]["false_present"],
        ),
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
