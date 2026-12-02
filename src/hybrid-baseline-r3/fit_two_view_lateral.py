"""Estimate one target-box coordinate from front and left-wrist reset images."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

import fit
from fit_high_resolution import baseline_inputs, full_crop, inputs_for, predict

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
DESTINATION = Path("/data1/zsh/MODELS/moe-act/codex/target-pose-2x5-two-view-lateral")
FRONT = "observation.images.front"
LEFT = "observation.images.left_wrist"


def left_crop(image):
    if image.shape != (256, 256, 3):
        raise ValueError(f"Unexpected left-wrist frame shape: {image.shape}")
    return image[:126, 150:].copy()


def model_input(images):
    return inputs_for([cv2.resize(image, (80, 80), interpolation=cv2.INTER_AREA) for image in images])


def tower():
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d((5, 5)), nn.Flatten(),
    )


class TwoViewLateral(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = tower()
        self.left = tower()
        self.head = nn.Sequential(nn.Linear(1600, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, front, left):
        return self.head(torch.cat((self.front(front), self.left(left)), dim=1)).flatten()


def expert_frames(rows):
    fit.CAMERA, fit.crop = FRONT, full_crop
    front = {row["seed"]: (row, pose, image) for row, pose, image in fit.decode_dataset(rows)}
    fit.CAMERA, fit.crop = LEFT, left_crop
    wrist = {row["seed"]: image for row, _, image in fit.decode_dataset(rows)}
    expected = {row["seed"] for row in rows}
    if front.keys() != expected or wrist.keys() != expected or len(expected) != len(rows):
        raise ValueError("Expected one frame from both views for each fixed training seed")
    ordered = sorted(expected)
    return (
        [front[seed][2] for seed in ordered], [wrist[seed] for seed in ordered],
        np.stack([front[seed][1] for seed in ordered]),
        [front[seed][0]["profile"] for seed in ordered], ordered,
    )


def read_image(file, crop):
    with av.open(str(file)) as clip:
        frame = next(clip.decode(video=0))
        return crop(frame.to_ndarray(format="bgr24"))


def independent_frames(control, used):
    entries = json.loads((control / "rollout-validation.json").read_text())["episodes"]
    front, left, poses, profiles = [], [], [], []
    for entry in entries:
        seed, profile = entry["seed"], entry["profile"]
        if seed in used:
            raise ValueError("Independent closed-loop seed appears in training")
        run = ROOT / f"benchmark-17k-2x5-heldout/results/{profile}-{seed}"
        trace = run / "trace" / f"seed_{seed}"
        report, = json.loads((run / "report.json").read_text())["episodes"]
        front.append(read_image(trace / "front.mp4", full_crop))
        left.append(read_image(trace / "left_wrist.mp4", left_crop))
        poses.append(fit.pose_label(report, entry))
        profiles.append(profile)
    return front, left, np.stack(poses), profiles


def fit_model(front, left, truth, profiles, train, coordinate):
    model = TwoViewLateral()
    labels = torch.from_numpy((truth[:, coordinate] - fit.LABEL_CENTER[coordinate]) / fit.LABEL_SCALE[coordinate])
    weight = torch.tensor([2.0 if profile == "advanced" else 1.0 for profile in profiles])
    ids = torch.from_numpy(np.flatnonzero(train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for epoch in range(28):
        for batch in ids[torch.randperm(len(ids))].split(48):
            jitter = 0.82 + 0.36 * torch.rand((len(batch), 3, 1, 1))
            model_front = (front[batch] * jitter).clamp(0, 1)
            model_left = (left[batch] * jitter.flip(1)).clamp(0, 1)
            errors = smooth_l1_loss(model(model_front, model_left), labels[batch], reduction="none")
            loss = (errors * weight[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 7 == 0:
            print(json.dumps({"epoch": epoch + 1, "loss": loss.item()}), flush=True)
    return model.eval()


def score(model, baseline, front, left, truth, profiles, axis):
    coordinate = ("x", "y").index(axis)
    original = predict(baseline, baseline_inputs(front))
    with torch.inference_mode():
        scaled = model(model_input(front), model_input(left)).numpy()
        refined = scaled * fit.LABEL_SCALE[coordinate] + fit.LABEL_CENTER[coordinate]
    result = {}
    for arm, estimate in (("front_cnn", original[:, coordinate]), ("two_view", refined)):
        values = np.abs(estimate - truth[:, coordinate]) * 1000
        result[arm] = {}
        for profile in ("all", *fit.PROFILES):
            subset = values[[item == profile or profile == "all" for item in profiles]]
            result[arm][profile] = {
                "count": len(subset), f"{axis}_median_mm": float(np.median(subset)),
                f"{axis}_p90_mm": float(np.quantile(subset, 0.9)), "count_above_4mm": int((subset > 4).sum()),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("x", "y"), default="x")
    args = parser.parse_args()
    torch.manual_seed(62317)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    control = ROOT / "target-pose-probe"
    split = json.loads((control / "validation.json").read_text())
    data = (ROOT / "sft-2x5-grasp-windows/windows.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != split["windows_sha256"]:
        raise ValueError("Expert window manifest changed")
    rows = json.loads(data)["episodes"]
    front, left, truth, profiles, seeds = expert_frames(rows)
    train = set(split["train_seeds"])
    validation = set(split["validation_seeds"])
    if train & validation or set(seeds) != train | validation:
        raise ValueError("Original expert split changed")
    in_train = np.array([seed in train for seed in seeds])
    coordinate = ("x", "y").index(args.axis)
    model = fit_model(model_input(front), model_input(left), truth, profiles, in_train, coordinate)
    baseline = fit.make_model().eval()
    baseline.load_state_dict(torch.load(control / "model.pt", weights_only=True, map_location="cpu"))
    expert = ([image for image, keep in zip(front, in_train, strict=True) if not keep],
              [image for image, keep in zip(left, in_train, strict=True) if not keep],
              truth[~in_train], [profile for profile, keep in zip(profiles, in_train, strict=True) if not keep])
    archive = independent_frames(control, train | validation)
    result = {"expert_holdout": score(model, baseline, *expert, args.axis),
              "archived_reset_holdout": score(model, baseline, *archive, args.axis)}
    destination = DESTINATION if args.axis == "x" else DESTINATION.with_name("target-pose-2x5-two-view-longitudinal")
    destination.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), destination / "model.pt")
    report_name = "two-view-validation.json" if args.axis == "x" else "two-view-longitudinal-validation.json"
    (RUN / report_name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["archived_reset_holdout"]))


if __name__ == "__main__":
    main()
