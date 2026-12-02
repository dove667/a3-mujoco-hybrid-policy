"""Fit the source front-group pose from an unoccluded 2×5 reset image."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn

CAMERA = "observation.images.front"
PROFILES = ("basic", "medium", "advanced")
VIDEO_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
LABEL_SCALE = np.array([0.02, 0.02, 0.08], dtype=np.float32)
LABEL_CENTER = np.array([0.095, 0.25, 0.0], dtype=np.float32)


def crop(image):
    if image.shape != (256, 256, 3):
        raise ValueError(f"Unexpected front image shape {image.shape}")
    return cv2.resize(image[65:175, 83:230], (64, 64), interpolation=cv2.INTER_AREA)


def assign_splits(rows):
    rng = random.Random(62317)
    split = {}
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Repeated episode seed")
    for profile in PROFILES:
        seeds = sorted(row["seed"] for row in rows if row["profile"] == profile)
        rng.shuffle(seeds)
        validation = set(seeds[:len(seeds) // 5])
        split.update({seed: "validation" if seed in validation else "train" for seed in seeds})
    return split


def pose_label(recorded, episode):
    if recorded["seed"] != episode["seed"]:
        raise ValueError(f"Incorrect metadata identity for {episode['seed']}")
    scene = recorded["randomization"]
    positions = np.asarray(scene["cookie_positions"][:5])
    w, x, y, z = np.asarray(scene["cookie_quaternions"][:5]).T
    headings = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    yaw = np.arctan2(np.sin(headings).mean(), np.cos(headings).mean())
    return np.array([*positions[:, :2].mean(axis=0), yaw], dtype=np.float32)



def decode_embedded(root, episodes, meta):
    pending = {row["episode_index"]: row for row in episodes}
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["episode_index", "frame_index", CAMERA], batch_size=128,
        ):
            first = batch.filter(pc.equal(batch.column("frame_index"), 0))
            for row in first.to_pylist():
                index = row["episode_index"]
                if index not in pending:
                    continue
                episode = pending.pop(index)
                encoded = row[CAMERA]["bytes"]
                if not encoded:
                    raise ValueError(f"Embedded image is missing bytes at {root}/{index}")
                image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Invalid embedded image at {root}/{index}")
                yield episode, pose_label(meta[index], episode), crop(image)
            if not pending:
                return
    raise ValueError(f"Missing embedded reset frames at {root}: {sorted(pending)}")


def decode_dataset(rows):
    by_root = defaultdict(list)
    for row in rows:
        by_root[Path(row["root"])].append(row)
    for root, episodes in by_root.items():
        info = json.loads((root / "meta/info.json").read_text())
        if info["fps"] != 20:
            raise ValueError(f"Expected 20 fps at {root}")
        meta = {
            row["episode_index"]: row for row in
            map(json.loads, (root / "a3_episode_metadata.jsonl").read_text().splitlines())
        }
        if info["features"][CAMERA]["dtype"] == "image":
            yield from decode_embedded(root, episodes, meta)
            continue
        video_rows = {}
        columns = ["episode_index", *(f"videos/{CAMERA}/{name}" for name in VIDEO_FIELDS)]
        for path in sorted((root / "meta/episodes").rglob("*.parquet")):
            for row in pq.ParquetFile(path).read(columns=columns).to_pylist():
                video_rows[row["episode_index"]] = row
        requests = defaultdict(list)
        for episode in episodes:
            index = episode["episode_index"]
            label = pose_label(meta[index], episode)
            video = video_rows[index]
            fields = {key: video[f"videos/{CAMERA}/{key}"] for key in VIDEO_FIELDS}
            path = root / info["video_path"].format(video_key=CAMERA, **fields)
            first = round(fields["from_timestamp"] * info["fps"])
            last = round(fields["to_timestamp"] * info["fps"])
            if last - first != episode["frames"]:
                raise ValueError(f"Front camera episode span changed at {root}/{index}")
            requests[path].append((first, episode, label))
        for path, clips in requests.items():
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                for first, episode, label in sorted(clips, key=lambda clip: clip[0]):
                    tick = round(first / info["fps"] / stream.time_base) + (stream.start_time or 0)
                    container.seek(tick, stream=stream, backward=True)
                    for frame in container.decode(stream):
                        if frame.pts is not None and frame.pts >= tick:
                            break
                    else:
                        raise ValueError(f"Cannot read video {path} frame {first}")
                    if frame.pts != tick:
                        raise ValueError(f"Unexpected timestamp in {path}: {frame.pts} != {tick}")
                    yield episode, label, crop(frame.to_ndarray(format="bgr24"))


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
        nn.Conv2d(16, 24, 3, stride=2), nn.ReLU(),
        nn.Conv2d(24, 32, 3, stride=2), nn.ReLU(),
        nn.Flatten(), nn.Linear(32 * 6 * 6, 64), nn.ReLU(), nn.Linear(64, 3),
    )


def fit(inputs, labels, indices):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(32):
        shuffled = indices[torch.randperm(len(indices))]
        for batch in shuffled.split(48):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(inputs[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    return model.eval()


def metrics(predicted, labels, profiles):
    errors = predicted - labels
    planar = np.linalg.norm(errors[:, :2], axis=1) * 1000
    yaw = np.rad2deg(np.abs(errors[:, 2]))
    statistics = {}
    for profile in ("all", *PROFILES):
        use = np.array([profile == "all" or p == profile for p in profiles])
        if not use.any():
            continue
        statistics[profile] = {
            "episodes": int(use.sum()),
            "xy_median_mm": float(np.median(planar[use])),
            "xy_p90_mm": float(np.percentile(planar[use], 90)),
            "yaw_median_deg": float(np.median(yaw[use])),
        }
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.manual_seed(62317)
    torch.set_num_threads(3)
    raw = args.windows.read_bytes()
    rows = json.loads(raw)["episodes"]
    split = assign_splits(rows)
    decoded = list(decode_dataset(rows))
    if len(decoded) != len(rows):
        raise ValueError("Some source episodes were not decoded")
    episodes, labels, images = zip(*decoded, strict=True)
    labels = np.stack(labels)
    inputs = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    normalized = torch.from_numpy((labels - LABEL_CENTER) / LABEL_SCALE)
    train = np.array([split[row["seed"]] == "train" for row in episodes])
    print({"train": int(train.sum()), "validation": int((~train).sum())}, flush=True)
    model = fit(inputs, normalized, torch.from_numpy(np.flatnonzero(train)))
    with torch.inference_mode():
        predicted = model(inputs[~train]).numpy() * LABEL_SCALE + LABEL_CENTER
    profiles = [row["profile"] for row, is_train in zip(episodes, train, strict=True) if not is_train]
    constant = np.tile(np.median(labels[train], axis=0), (len(predicted), 1))
    result = {
        "windows_sha256": hashlib.sha256(raw).hexdigest(),
        "validation": metrics(predicted, labels[~train], profiles),
        "constant_baseline": metrics(constant, labels[~train], profiles),
        "train_seeds": sorted(seed for seed, part in split.items() if part == "train"),
        "validation_seeds": sorted(seed for seed, part in split.items() if part == "validation"),
    }
    torch.save(model.state_dict(), args.output / "model.pt")
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["validation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
