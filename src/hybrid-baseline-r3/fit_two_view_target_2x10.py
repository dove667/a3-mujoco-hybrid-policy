"""Fit the reset target-box XY and yaw from front and left-wrist RGB."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

import fit
from fit_high_resolution import baseline_inputs, predict
from fit_two_view_lateral import expert_frames, full_crop, left_crop, model_input, read_image, tower


class TwoViewTargetPose(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = tower()
        self.wrist = tower()
        self.head = nn.Sequential(nn.Linear(1600, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 3))

    def forward(self, front, wrist):
        return self.head(torch.cat((self.front(front), self.wrist(wrist)), dim=1))


def fit_pose(front, wrist, truth, profiles, train):
    model = TwoViewTargetPose()
    labels = torch.from_numpy((truth - fit.LABEL_CENTER) / fit.LABEL_SCALE)
    weights = torch.tensor([2.0 if profile == "advanced" else 1.0 for profile in profiles])
    ids = torch.from_numpy(np.flatnonzero(train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for epoch in range(28):
        for batch in ids[torch.randperm(len(ids))].split(32):
            jitter = 0.82 + 0.36 * torch.rand((len(batch), 3, 1, 1))
            predicted = model((front[batch] * jitter).clamp(0, 1), (wrist[batch] * jitter.flip(1)).clamp(0, 1))
            error = smooth_l1_loss(predicted, labels[batch], reduction="none").mean(dim=1)
            loss = (error * weights[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 7 == 0:
            print(json.dumps({"epoch": epoch + 1, "loss": loss.item()}), flush=True)
    return model.eval()


def compare(model, baseline, front, wrist, labels, profiles, seeds):
    original = predict(baseline, baseline_inputs(front))
    with torch.inference_mode():
        two_view = model(model_input(front), model_input(wrist)).numpy() * fit.LABEL_SCALE + fit.LABEL_CENTER
    return {
        "front": fit.metrics(original, labels, profiles),
        "two_view": fit.metrics(two_view, labels, profiles),
        "cases": [
            {"seed": seed, "truth": actual.tolist(), "front": base.tolist(), "two_view": refined.tolist()}
            for seed, actual, base, refined in zip(seeds, labels, original, two_view, strict=True)
        ],
    }


def independent_reports(paths, assigned_seeds):
    front, wrist, labels, profiles, seeds = [], [], [], [], []
    for path in paths:
        report = json.loads(path.read_text())
        (episode,) = report["episodes"]
        seed = episode["seed"]
        if report["run"]["task"] != "2x10" or seed in assigned_seeds or seed in seeds:
            raise ValueError(f"Unexpected or overlapping holdout report: {path}")
        trace = path.parent / "trace" / f"seed_{seed}"
        front.append(read_image(trace / "front.mp4", full_crop))
        wrist.append(read_image(trace / "left_wrist.mp4", left_crop))
        labels.append(fit.pose_label(episode, episode))
        profiles.append(report["run"]["profile"])
        seeds.append(seed)
    return front, wrist, np.stack(labels), profiles, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    torch.manual_seed(62317)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    raw = args.manifest.read_bytes()
    split = json.loads((args.baseline / "validation.json").read_text())
    if hashlib.sha256(raw).hexdigest() != split["windows_sha256"]:
        raise ValueError("Original target-pose data changed")
    rows = json.loads(raw)["episodes"]
    front, wrist, truth, profiles, seeds = expert_frames(rows)
    train, validation = set(split["train_seeds"]), set(split["validation_seeds"])
    if train & validation or set(seeds) != train | validation:
        raise ValueError("Original target-pose split changed")
    use = np.array([seed in train for seed in seeds])
    model = fit_pose(model_input(front), model_input(wrist), truth, profiles, use)
    baseline = fit.make_model().eval()
    baseline.load_state_dict(torch.load(args.baseline / "model.pt", weights_only=True, map_location="cpu"))
    selected = np.flatnonzero(~use)
    expert = ([front[i] for i in selected], [wrist[i] for i in selected], truth[selected],
              [profiles[i] for i in selected], [seeds[i] for i in selected])
    independent = independent_reports(args.reports, train | validation)
    report = {"expert_holdout": compare(model, baseline, *expert),
              "rollout_holdout": compare(model, baseline, *independent)}
    torch.save(model.state_dict(), args.output / "model.pt")
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
