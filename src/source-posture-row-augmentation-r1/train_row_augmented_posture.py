"""Compare matched posture fine-tuning with and without world-space row shifts."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from torch.nn import functional

from conditional_posture_reader import ConditionalPostureReader
from native_case_closure import digest
from slot_presence_model import make_model
from train_conditional_posture import ARCHITECTURE, load_conditional_data


ROOT = Path(__file__).resolve().parents[2]
DATA_PLAN = ROOT / "experiments/2026-11-28-source-plan-calibration-r1/plan.json"
ROW_OFFSETS_M = (0., -.0015, .0015, -.003, .003)
RATE = .0001
STEPS = 600
THRESHOLDS = (.95, .98, .99)


def report(**payload):
    print("::orx:: " + json.dumps(payload), flush=True)


def guarded(output):
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise RuntimeError("Research volume has less than 20 GiB available")
    if sum(path.stat().st_size for path in output.iterdir() if path.is_file()) > 12 * 1024**2:
        raise RuntimeError("Posture experiment exceeded its 12 MiB allocation")


def shift_crops(data, reader):
    sources = {}
    for root in map(Path, json.loads(DATA_PLAN.read_text())["datasets"]):
        for row in map(json.loads, (root / "episodes.jsonl").read_text().splitlines()):
            if row["split"] in ("train", "validation") and row["profile"] == "basic":
                front = row["images"]["front"]["sha256"]
                wrist = row["images"]["left_wrist"]["sha256"]
                sources[(front, wrist)] = root

    def rgb(root, row, camera):
        image = row["images"][camera]
        path = root / image["path"]
        if digest(path) != image["sha256"]:
            raise ValueError(f"Training image digest changed: {path}")
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    for split_number, (split, bank) in enumerate(data.items(), 1):
        count = len(bank["images"])
        shifted = torch.empty((len(ROW_OFFSETS_M), count, 3, 16, 32), dtype=torch.uint8)
        valid = torch.empty((len(ROW_OFFSETS_M), count), dtype=torch.bool)
        for index, row in enumerate(bank["rows"]):
            root = sources[(row["images"]["front"]["sha256"], row["images"]["left_wrist"]["sha256"])]
            front = rgb(root, row, "front")
            wrist = rgb(root, row, "left_wrist")
            endpoints = reader.grid.read({
                "observation.images.front": front, "observation.images.left_wrist": wrist,
            })
            broad = endpoints[2:] - endpoints[:2]
            row_axis = np.array([-broad[1], broad[0]]) / np.linalg.norm(broad)
            slots = slice(index * 80, (index + 1) * 80)
            for offset_id, offset in enumerate(ROW_OFFSETS_M):
                anchor = endpoints + np.tile(offset * row_axis, 2)
                patches, validity, _ = reader.sampler.sample(front, anchor)
                shifted[offset_id, slots] = torch.from_numpy(patches).permute(0, 3, 1, 2)
                valid[offset_id, slots] = torch.from_numpy(validity >= .95)
        if not torch.equal(shifted[0], bank["images"]):
            raise ValueError(f"Base crop reconstruction differs for {split}")
        bank["shifted"] = shifted
        bank["shift_valid"] = valid
        print(json.dumps({"split": split, "contexts": len(bank["rows"]), "offsets": len(ROW_OFFSETS_M)}),
              flush=True)
        report(step=1 + split_number, of=1 + len(data))


@torch.inference_mode()
def assess(model, bank):
    model.eval()
    labels = bank["labels"].flatten()
    occupied = bank["active"].flatten()
    rows = []
    for offset, (images, valid) in enumerate(zip(bank["shifted"], bank["shift_valid"], strict=True)):
        logits = torch.cat([model(batch.float() / 255) for batch in images.split(512)])
        accepted = occupied & valid
        upright, tilted = accepted & labels.bool(), accepted & ~labels.bool()
        loss = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        score = logits.sigmoid()
        rows.append({
            "row_offset_m": ROW_OFFSETS_M[offset],
            "balanced_bce": float((loss[upright].mean() + loss[tilted].mean()) / 2),
            "upright": int(upright.sum()), "tilted": int(tilted.sum()),
            "thresholds": {str(t): {"upright_accepted": int((upright & (score >= t)).sum()),
                                   "tilted_accepted": int((tilted & (score >= t)).sum())}
                           for t in THRESHOLDS},
        })
    return rows


def fit(bank, validation, weights, use_shifts, output):
    torch.manual_seed(2611308)
    model = make_model()
    model.load_state_dict(weights, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=.01)
    generator = torch.Generator().manual_seed(2611309)
    labels = bank["labels"].flatten()
    active = bank["active"].flatten() & bank["shift_valid"][0]
    pools = [torch.nonzero(mask).flatten() for mask in (active & labels.bool(), active & ~labels.bool())]
    role = "row_jitter" if use_shifts else "matched_no_jitter"
    checkpoints = []
    for step in range(1, STEPS + 1):
        ids = torch.cat([pool[torch.randint(len(pool), (128,), generator=generator)] for pool in pools])
        shift = torch.randint(len(ROW_OFFSETS_M) - 1, (256,), generator=generator) + 1
        change = torch.rand(256, generator=generator) < .5
        shift[~change | ~bank["shift_valid"][shift, ids]] = 0
        if not use_shifts:
            shift.zero_()
        brightness = .8 + .4 * torch.rand((256, 1, 1, 1), generator=generator)
        images = (bank["shifted"][shift, ids].float() / 255 * brightness).clamp_(0, 1)
        model.train()
        loss = functional.binary_cross_entropy_with_logits(model(images), labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            report(step=step + (STEPS if use_shifts else 0), of=2 * STEPS,
                   m={"train_loss": float(loss.detach())})
        if step in (300, STEPS):
            guarded(output)
            validation_metrics = assess(model, validation)
            path = output / f"{role}-{step}.pt"
            torch.save({"architecture": ARCHITECTURE, "weights": model.state_dict(),
                        "row_augmentation": use_shifts, "step": step, "rate": RATE}, path)
            checkpoints.append({"step": step, "checkpoint": path.name,
                                "checkpoint_sha256": digest(path), "validation": validation_metrics})
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("posture_weights", type=Path)
    parser.add_argument("grid_weights", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Training requires the server CPU environment")
    args.output.mkdir()
    guarded(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    reader = ConditionalPostureReader(args.posture_weights, args.grid_weights)
    report(phase="crops", step=0, of=3, unit="crop bank milestones")
    data, inputs = load_conditional_data()
    report(step=1, of=3)
    inputs.update((args.posture_weights, args.grid_weights, Path(__file__)))
    input_digests = {path: digest(path) for path in inputs}
    with (args.output / "inputs.sha256").open("x") as manifest:
        for path, value in sorted(input_digests.items()):
            manifest.write(f"{value}  {path}\n")
    plan = {"scope": "Archived train and validation seeds only", "offsets_m": ROW_OFFSETS_M,
            "train_fraction_shifted": .5, "rate": RATE, "steps_per_role": STEPS, "batch_size": 256,
            "roles": ["matched_no_jitter", "row_jitter"], "posture_initial_sha256": digest(args.posture_weights)}
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shift_crops(data, reader)
    initial = assess(reader.model, data["validation"])
    weights = reader.model.state_dict()
    report(phase="training", step=0, of=2 * STEPS, unit="optimizer updates")
    results = {role: fit(data["train"], data["validation"], weights, use_shifts, args.output)
               for role, use_shifts in (("matched_no_jitter", False), ("row_jitter", True))}
    report(phase="close", step=0, of=1, unit="validation receipt")
    if any(digest(path) != sha256 for path, sha256 in input_digests.items()):
        raise ValueError("Training inputs changed during the trial")
    (args.output / "summary.json").write_text(
        json.dumps({"plan": plan, "frozen_validation": initial, "fine_tuning": results}, indent=2) + "\n"
    )
    headline = {}
    for name, metrics in (
        ("frozen", initial), ("control", results["matched_no_jitter"][-1]["validation"]),
        ("row_jitter", results["row_jitter"][-1]["validation"]),
    ):
        headline[f"{name}_upright"] = metrics[0]["thresholds"]["0.99"]["upright_accepted"]
        headline[f"{name}_tilted"] = metrics[0]["thresholds"]["0.99"]["tilted_accepted"]
    report(step=1, of=1, m=headline)


if __name__ == "__main__":
    main()
