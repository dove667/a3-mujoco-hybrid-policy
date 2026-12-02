"""Fit 2×5 target pose with the full crop and heavier advanced-scene supervision."""

import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch import nn

import fit

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
DESTINATION = Path("/data1/zsh/MODELS/moe-act/codex/target-pose-2x5-localization-v2")
SEED = 62317


def full_crop(image):
    if image.shape != (256, 256, 3):
        raise ValueError(f"Unexpected camera image shape: {image.shape}")
    return image[118:224, 4:112].copy()


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(40, 48, 3, stride=2, padding=1), nn.SiLU(),
        nn.Flatten(), nn.Linear(48 * 7 * 7, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 3),
    )


def baseline_inputs(full):
    smaller = [cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA) for image in full]
    return inputs_for(smaller)


def inputs_for(images):
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255


def predict(model, inputs):
    with torch.inference_mode():
        features = torch.cat([model(batch) for batch in inputs.split(48)]).numpy()
    return features * fit.LABEL_SCALE + fit.LABEL_CENTER


def fit_pose(inputs, labels, profiles, train):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    normalized = torch.from_numpy((labels - fit.LABEL_CENTER) / fit.LABEL_SCALE)
    weights = torch.tensor([3.0 if profile == "advanced" else 1.0 for profile in profiles])
    fixed = torch.from_numpy(np.flatnonzero(train))
    for epoch in range(32):
        ids = fixed[torch.randperm(len(fixed))]
        for batch in ids.split(48):
            optimizer.zero_grad(set_to_none=True)
            pointwise = nn.functional.smooth_l1_loss(model(inputs[batch]), normalized[batch], reduction="none")
            risk = (pointwise.mean(1) * weights[batch]).mean() / weights[batch].mean()
            risk.backward()
            optimizer.step()
        if (epoch + 1) % 8 == 0:
            print(json.dumps({"epoch": epoch + 1, "last_batch_loss": risk.item()}), flush=True)
    return model.eval()


def heldout_rollouts(baseline_dir, seen):
    examples = json.loads((baseline_dir / "rollout-validation.json").read_text())["episodes"]
    images, labels, profiles = [], [], []
    results = ROOT / "benchmark-17k-2x5-heldout/results"
    for example in examples:
        seed, profile = example["seed"], example["profile"]
        if seed in seen:
            raise ValueError("Held-out rollout overlaps the expert examples")
        case = results / f"{profile}-{seed}"
        report = json.loads((case / "report.json").read_text())["episodes"][0]
        images_file = case / "trace" / f"seed_{seed}" / "front.mp4"
        with av.open(str(images_file)) as stream:
            frame = next(stream.decode(video=0))
            images.append(full_crop(frame.to_ndarray(format="bgr24")))
        labels.append(fit.pose_label(report, example))
        profiles.append(profile)
    return images, np.stack(labels), profiles


def main():
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    baseline_dir = ROOT / "target-pose-probe"
    validation = json.loads((baseline_dir / "validation.json").read_text())
    windows = ROOT / "sft-2x5-grasp-windows/windows.json"
    raw = windows.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != validation["windows_sha256"]:
        raise ValueError("Target-pose training provenance changed")
    rows = json.loads(raw)["episodes"]
    train_seeds = set(validation["train_seeds"])
    val_seeds = set(validation["validation_seeds"])
    if train_seeds & val_seeds or {episode["seed"] for episode in rows} != train_seeds | val_seeds:
        raise ValueError("Training source differs from the existing seed split")
    fit.crop = full_crop
    decoded = list(fit.decode_dataset(rows))
    if len(decoded) != len(rows):
        raise ValueError("Some fixed-split images did not decode")
    episodes, labels, images = zip(*decoded, strict=True)
    labels = np.stack(labels)
    profiles = [row["profile"] for row in episodes]
    train = np.array([row["seed"] in train_seeds for row in episodes])
    print(json.dumps({"train": int(train.sum()), "validation": int((~train).sum())}), flush=True)
    model = fit_pose(inputs_for(images), labels, profiles, train)
    baseline = fit.make_model().eval()
    baseline.load_state_dict(torch.load(baseline_dir / "model.pt", weights_only=True, map_location="cpu"))

    evaluation = {
        "expert_holdout": (
            [image for image, used in zip(images, train, strict=True) if not used],
            labels[~train], [profile for profile, used in zip(profiles, train, strict=True) if not used],
        ),
        "closed_loop_holdout": heldout_rollouts(baseline_dir, train_seeds | val_seeds),
    }
    metrics = {}
    for split, (frames, truth, cases) in evaluation.items():
        metrics[split] = {
            "full_crop": fit.metrics(predict(model, inputs_for(frames)), truth, cases),
            "baseline": fit.metrics(predict(baseline, baseline_inputs(frames)), truth, cases),
        }
    DESTINATION.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), DESTINATION / "model.pt")
    result = {"model": str(DESTINATION / "model.pt"), "windows_sha256": digest, "metrics": metrics}
    (RUN / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
