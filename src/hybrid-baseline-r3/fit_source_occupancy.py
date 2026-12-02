"""Train source occupancy from learner views, with a reset-frame ablation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_plan import file_digest

SEED = 673432
TASKS = ("2x5", "2x10")
RATES = (3e-4, 1e-3)
CHECKPOINTS = (300, 900)


class OccupancyEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 6)), nn.Flatten(),
        )
        self.output = nn.Sequential(nn.Linear(64 * 24 + 1, 96), nn.SiLU(), nn.Linear(96, 20))

    def forward(self, images, task_ids):
        return self.output(torch.cat((self.features(images), task_ids[:, None].float()), dim=1))


def read_video(path, frame_indices, expected_frames, crop_box=(65, 175, 83, 230)):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != expected_frames:
            raise ValueError(f"Video and trace frame counts differ: {path}")
        images = {}
        top, bottom, left, right = crop_box
        for frame in sorted(frame_indices):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError(f"Cannot seek {path} frame {frame}")
            success, image = capture.read()
            if (not success or image.shape != (256, 256, 3)
                    or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1):
                raise ValueError(f"Wrong video frame at {path}/{frame}")
            crop = cv2.resize(image[top:bottom, left:right], (96, 64), interpolation=cv2.INTER_AREA)
            images[frame] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        return images
    finally:
        capture.release()


def load_examples(root, rows, device):
    groups = defaultdict(list)
    for row in rows:
        groups[row["video"]].append(row)
    metadata, images, labels = [], [], []
    for relative, observations in groups.items():
        (expected,) = {row["expected_video_frames"] for row in observations}
        indices = {0, *(row["frame_index"] for row in observations)}
        frames = read_video(root / relative, indices, expected)
        for row in observations:
            metadata.append(row)
            images.append(np.concatenate((frames[row["frame_index"]], frames[0]), axis=0))
            labels.append([not value for value in row["source_present_by_rank"]])
    if not metadata:
        raise ValueError("No labelled occupancy frames")
    return {
        "images": torch.from_numpy(np.stack(images)).to(device).float() / 255,
        "labels": torch.tensor(labels, device=device, dtype=torch.float32),
        "task": torch.tensor([TASKS.index(row["task"]) for row in metadata], device=device),
        "rows": metadata,
    }


def tensor_input(images, use_reset):
    if use_reset:
        return images
    return torch.cat((images[:, :3], torch.zeros_like(images[:, 3:])), dim=1)


@torch.inference_mode()
def evaluate(model, data, use_reset):
    predictions = []
    for frames, task_ids in zip(data["images"].split(32), data["task"].split(32), strict=True):
        predictions.append(model(tensor_input(frames, use_reset), task_ids) >= 0)
    predicted = torch.cat(predictions)
    missing = data["labels"].bool()
    rows = []
    for role in ("validation", "learner_transfer"):
        for task in TASKS:
            indices = [index for index, row in enumerate(data["rows"])
                       if row["role"] == role and row["task"] == task]
            if not indices:
                continue
            labels, guesses = missing[indices], predicted[indices]
            correct_missing = (labels & guesses).sum()
            f1 = 2 * correct_missing / (labels.sum() + guesses.sum()).clamp_min(1)
            rows.append({
                "role": role, "task": task, "frames": len(indices),
                "seeds": len({data["rows"][i]["seed"] for i in indices}),
                "missing_rank_f1": float(f1),
                "exact_inventory_accuracy": float((labels == guesses).all(dim=1).float().mean()),
            })
    return rows


def fit(data, use_reset, rate, device, output):
    torch.manual_seed(SEED)
    model = OccupancyEstimator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.02)
    sampler = torch.Generator(device=device).manual_seed(SEED)
    train = [torch.tensor([index for index, row in enumerate(data["rows"])
                           if row["role"] == "train" and row["task"] == task], device=device) for task in TASKS]
    if any(indices.numel() < 8 for indices in train):
        raise ValueError("Both tasks require independently assigned training examples")
    report = []
    for step in range(1, CHECKPOINTS[-1] + 1):
        indices = torch.cat([group[torch.randint(len(group), (16,), generator=sampler, device=device)]
                             for group in train])
        logits = model(tensor_input(data["images"][indices], use_reset), data["task"][indices])
        objective = F.binary_cross_entropy_with_logits(logits, data["labels"][indices], pos_weight=logits.new_tensor(2))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in CHECKPOINTS:
            key = "paired" if use_reset else "current"
            path = output / f"{key}-lr-{rate:.0e}-step-{step:04d}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({"weights": model.state_dict(), "use_reset": use_reset, "rate": rate, "step": step}, temporary)
            temporary.replace(path)
            row = {"use_reset": use_reset, "rate": rate, "step": step,
                   "metrics": evaluate(model.eval(), data, use_reset), "weights": str(path)}
            print(json.dumps(row), flush=True)
            report.append(row)
            model.train()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    directory = Path(__file__).resolve().parent
    manifest = args.manifest or directory / "source-occupancy-targets.json"
    rows = json.loads(manifest.read_text())["rows"]
    if args.preflight:
        chosen = [next(row for row in rows if row["task"] == task) for task in TASKS]
        data = load_examples(directory.parent, chosen, torch.device("cpu"))
        result = OccupancyEstimator()(data["images"], data["task"])
        if result.shape != data["labels"].shape or not result.isfinite().all():
            raise ValueError("Sensor input shape differs from occupancy labels")
        print(json.dumps({"frames": len(chosen), "shape": list(result.shape), "label_sha256": file_digest(manifest)}))
        return
    device = torch.device("cuda")
    data = load_examples(directory.parent, rows, device)
    output = args.output or directory / "source-occupancy-weights"
    output.mkdir(exist_ok=False)
    runs = [row for use_reset in (False, True) for rate in RATES
            for row in fit(data, use_reset, rate, device, output)]
    result = {"manifest_sha256": file_digest(manifest), "code_sha256": file_digest(Path(__file__).resolve()),
              "frames": len(rows), "results": runs}
    (output / "summary.tmp").write_text(json.dumps(result, indent=2) + "\n")
    (output / "summary.tmp").replace(output / "summary.json")


if __name__ == "__main__":
    main()
