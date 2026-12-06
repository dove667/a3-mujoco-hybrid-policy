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
