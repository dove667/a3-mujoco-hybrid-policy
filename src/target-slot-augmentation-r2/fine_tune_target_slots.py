"""Fine-tune the original slot head with mixed original/color-augmented supervision."""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from target_slot_augmentation import augment_cookie_colors
from target_slot_model import TargetSlotSampler, make_model, tensor
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_banks(config):
    sampler = TargetSlotSampler(load_config(resource_root() / "configs/cookie_batch.yaml"))
    rng = np.random.default_rng(291121)
    banks, seed_splits, image_splits = {}, {}, {}
    for name in config["datasets"]:
        dataset = Path(name)
        for line in (dataset / "episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["status"] != "complete":
                raise ValueError("Dataset contains an incomplete receipt")
            split = row["split"]
            if seed_splits.setdefault(row["seed"], split) != split:
                raise ValueError("Seed leakage across splits")
            if row["offline_labels"]["capacity"] != 10:
                continue
            metadata = row["reset_metadata"]
            scenario = metadata.get("scenario") or {}
            poses = scenario.get("initial_target_bin_poses") or [{
                "position": metadata["target_bin_position"],
                "quaternion": metadata["target_bin_quaternion"]}]
            if len(poses) != 1 or row["profile"] != "basic":
                continue
            item = row["images"]["front"]
            path = dataset / item["path"]
            if digest(path) != item["sha256"]:
                raise ValueError("Training image changed")
            if image_splits.setdefault(item["sha256"], split) != split:
                raise ValueError("Image leakage across splits")
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            q = np.asarray(poses[0]["quaternion"])
            yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                             1 - 2 * (q[2]**2 + q[3]**2))
            center = np.asarray(poses[0]["position"][:2])
            occupied = np.zeros(10, dtype=np.float32)
            occupied[scenario.get("prefilled_slot_ids", [])] = 1
            if int(occupied.sum()) != sum(scenario.get("initial_target_counts", [0])):
                raise ValueError("Offline occupancy labels disagree")
            # GT is used only to define offline supervised labels and training crops.
            # Actor-domain evaluation must separately use publicly inferred poses.
            variants = [(center, yaw)]
            for jitter_m in ([.001, .002] if split == "train" else [.001]):
                variants.append((center + rng.normal(0, jitter_m, 2),
                                 yaw + rng.normal(0, .02)))
            for variant, (xy, angle) in enumerate(variants):
                patches, valid = sampler.sample(image, xy, angle)
                if valid.min() < .99:
                    raise ValueError("Offline target crop leaves native image")
                banks.setdefault(split, []).append({
                    "patches": patches, "labels": occupied,
                    "seed": row["seed"], "task": row["task"], "variant": variant})
    result = {}
    for split, rows in banks.items():
        result[split] = {
            "patches": torch.from_numpy(np.stack([r.pop("patches") for r in rows])),
            "labels": torch.from_numpy(np.stack([r.pop("labels") for r in rows])),
            "rows": rows,
        }
    if set(result) != {"train", "validation", "test"}:
        raise ValueError("Missing seed split")
    return result


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    flat = bank["patches"].flatten(0, 1)
    probabilities = torch.cat([model(tensor(chunk.numpy())).sigmoid().flatten()
                               for chunk in flat.split(512)]).reshape(-1, 10)
    exact = ((probabilities >= .5) == bank["labels"].bool()).all(-1)
    confident = ((probabilities <= .05) | (probabilities >= .95)).all(-1)
    bce = F.binary_cross_entropy(probabilities, bank["labels"])
    return {"boxes_with_pose_variants": len(exact), "exact_masks": int(exact.sum()),
            "confident_correct": int((confident & exact).sum()),
            "confident_wrong": int((confident & ~exact).sum()),
            "bce": float(bce), "exact_fraction": float(exact.float().mean()),
            "by_variant": {str(v): {
                "boxes": sum(r["variant"] == v for r in bank["rows"]),
                "exact_masks": sum(bool(exact[i]) for i, r in enumerate(bank["rows"])
                                   if r["variant"] == v)}
                for v in sorted({r["variant"] for r in bank["rows"]})}}


def train(config, banks, rate, output):
    output.mkdir()
    torch.manual_seed(291122)
    model = make_model()
    model.load_state_dict(torch.load(config["initial_checkpoint"], map_location="cpu", weights_only=True)["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    flat = banks["train"]["patches"].flatten(0, 1)
    labels = banks["train"]["labels"].flatten()
    generator = torch.Generator().manual_seed(291123)
    augmentation_generator = torch.Generator().manual_seed(291125)
    best, curve = None, []
    for step in range(1, config["steps"] + 1):
        model.train()
        indices = torch.randint(len(flat), (config["batch_size"],), generator=generator)
        images = tensor(flat[indices].numpy())
        augmented = torch.rand(len(images), generator=augmentation_generator) < config["augmentation_fraction"]
        images[augmented] = augment_cookie_colors(images[augmented], augmentation_generator)
        gain = .9 + .2 * torch.rand(len(images), 1, 1, 1, generator=generator)
        images = (images * gain).clamp(0, 1)
        loss = F.binary_cross_entropy_with_logits(model(images).flatten(), labels[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            metrics = measure(model, banks["validation"])
            record = {"step": step, "train_loss": float(loss.detach()), **metrics}
            curve.append(record)
            # Select by exact validation masks, then BCE; never by test outcomes.
            rank = (-metrics["exact_fraction"], metrics["confident_wrong"], metrics["bce"])
            if best is None or rank < best[0]:
                best = rank, record
                torch.save({"weights": model.state_dict(), "step": step,
                            "rate": rate, "config": config,
                            "input_contract": "Native front RGB plus public target pose/CAD"},
                           output / "selected.pt")
            print(json.dumps({"rate": rate, **record}), flush=True)
    (output / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
    return {"rate": rate, "validation": best[1],
            "checkpoint": str(output / "selected.pt"),
            "sha256": digest(output / "selected.pt")}


def main():
    lane = Path(sys.argv[1]).resolve()
    config = json.loads((lane / "config.json").read_text())
    if digest(Path(config["initial_checkpoint"])) != config["initial_checkpoint_sha256"]:
        raise ValueError("Original initialization checkpoint changed")
    torch.set_num_threads(config["threads"])
    started = time.time()
    banks = load_banks(config)
    print(json.dumps({"bank_shapes": {k: list(v["patches"].shape)
                                     for k, v in banks.items()}}), flush=True)
    results = [train(config, banks, rate, lane / ("lr" + str(rate)))
               for rate in config["rates"]]
    selected = min(results, key=lambda r: (-r["validation"]["exact_fraction"],
                                          r["validation"]["confident_wrong"], r["validation"]["bce"]))
    model = make_model()
    model.load_state_dict(torch.load(selected["checkpoint"], weights_only=True)["weights"])
    test = measure(model, banks["test"])
    summary = {"status": "complete", "config": config, "trials": results,
               "selected": selected, "test_after_selection": test,
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "elapsed_seconds": time.time() - started,
               "scope": "Offline GT-anchor crop study with jitter;not actor-domain or native gain",
               "adopted": False}
    (lane / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
