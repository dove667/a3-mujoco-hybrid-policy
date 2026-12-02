"""Probe fine counts from frozen public-image features before changing the actor."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from column_count_labels import offline_column_counts
from prefill_context_model import PrefillContextModel


def image_tensors(path):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    crop = rgb[round(h * 0.43) : round(h * 0.72), round(w * 0.12) : round(w * 0.44)]
    full = torch.from_numpy(cv2.resize(rgb, (160, 128))).permute(2, 0, 1).float() / 255
    local = torch.from_numpy(cv2.resize(crop, (64, 64))).permute(2, 0, 1).float() / 255
    return full, local


def features(config):
    dataset = Path(config["dataset"])
    rows = [
        json.loads(line)
        for line in (dataset / "episodes.jsonl").read_text().splitlines()
    ]
    base = torch.load(config["base_checkpoint"], map_location="cpu", weights_only=True)
    model = PrefillContextModel().eval()
    model.load_state_dict(base["weights"])
    model.requires_grad_(False)
    valid = [(row, offline_column_counts(row)) for row in rows]
    valid = [(row, label) for row, label in valid if label is not None]
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(valid), 64):
            group = valid[start : start + 64]
            images = [
                image_tensors(dataset / row["images"]["front"]["path"])
                for row, _ in group
            ]
            full = torch.stack([pair[0] for pair in images])
            local = torch.stack([pair[1] for pair in images])
            outputs.append(
                torch.cat(
                    (model.context(full), model.local(local).clamp(-12, 12) / 6), -1
                )
            )
    return (
        torch.cat(outputs),
        torch.tensor([label for _, label in valid]),
        [{k: row[k] for k in ("group", "task", "seed", "split")} for row, _ in valid],
    )


def metrics(head, x, y):
    with torch.inference_mode():
        logits = head(x).reshape(-1, 2, 6)
        p = logits.softmax(-1)
        pred = p.argmax(-1)
        confidence = p.gather(-1, pred[..., None]).squeeze(-1)
        half = ((pred[:, 0] == 5) & (pred[:, 1] == 0)) | (
            (pred[:, 0] == 0) & (pred[:, 1] == 5)
        )
        route = half & (confidence.min(-1).values >= 0.95)
        exact = (pred == y).all(-1)
        return dict(
            frames=len(y),
            exact_count_pair_accuracy=float(exact.float().mean()),
            column_mae=float((pred - y).abs().float().mean()),
            confident_half_routes=int(route.sum()),
            wrong_confident_half_routes=int((route & ~exact).sum()),
        )


def fit(x, y, metadata, rate, steps, output, base_reference):
    masks = {
        s: torch.tensor([r["split"] == s for r in metadata])
        for s in ("train", "validation", "test")
    }
    train_x, train_y = x[masks["train"]], y[masks["train"]]
    mean = train_x.mean(0)
    scale = train_x.std(0).clamp_min(0.05)
    x = (x - mean) / scale
    train_x = x[masks["train"]]
    torch.manual_seed(271127)
    head = nn.Linear(67, 12)
    optimizer = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(271127)
    weights = []
    for column in (0, 1):
        frequencies = torch.bincount(train_y[:, column], minlength=6).float()
        if (frequencies == 0).any():
            raise ValueError("A count class is absent from training")
        weights.append(frequencies.rsqrt() / frequencies.rsqrt().mean())
    best = None
    curve = []
    for step in range(steps + 1):
        if step % 50 == 0:
            validation = metrics(head, x[masks["validation"]], y[masks["validation"]])
            curve.append(dict(step=step, validation=validation))
            key = (validation["exact_count_pair_accuracy"], -validation["column_mae"])
            if best is None or key > best["key"]:
                best = dict(
                    key=key,
                    step=step,
                    validation=validation,
                    weights=copy.deepcopy(head.state_dict()),
                )
        if step == steps:
            break
        ids = torch.randint(len(train_x), (128,), generator=generator)
        logits = head(train_x[ids]).reshape(-1, 2, 6)
        loss = sum(
            F.cross_entropy(logits[:, c], train_y[ids, c], weight=weights[c])
            for c in (0, 1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    output.mkdir()
    torch.save(
        dict(
            schema="frozen-public-prefill-features67-column-counts-r1",
            count_head=best["weights"],
            feature_mean=mean,
            feature_scale=scale,
            base_checkpoint=base_reference["path"],
            base_sha256=base_reference["sha256"],
            selected_step=best["step"],
        ),
        output / "selected.pt",
    )
    (output / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
    return dict(
        learning_rate=rate,
        selected_step=best["step"],
        validation=best["validation"],
        checkpoint=str(output / "selected.pt"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", type=Path)
    args = parser.parse_args()
    config = json.loads((args.lane / "config.json").read_text())
    if (args.lane / "summary.json").exists():
        raise FileExistsError("Preserve earlier probe")
    torch.set_num_threads(4)
    x, y, metadata = features(config)
    np.savez_compressed(
        args.lane / "frozen-features.npz", features=x.numpy(), labels=y.numpy()
    )
    (args.lane / "feature-index.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = [
        fit(
            x,
            y,
            metadata,
            rate,
            config["steps_each"],
            args.lane / f"lr{rate}",
            {"path": config["base_checkpoint"], "sha256": config["base_sha256"]},
        )
        for rate in config["learning_rates"]
    ]
    selected = max(
        results,
        key=lambda r: (
            r["validation"]["exact_count_pair_accuracy"],
            -r["validation"]["column_mae"],
        ),
    )
    saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
    head = nn.Linear(67, 12)
    head.load_state_dict(saved["count_head"])
    normalized = (x - saved["feature_mean"]) / saved["feature_scale"]
    test = torch.tensor([r["split"] == "test" for r in metadata])
    report = dict(
        status="complete",
        scope="Frozen-feature supervised feasibility probe; no actor integration or native gain claim",
        valid_single_small_rows=len(y),
        bypassed_multi_or_large=config["dataset_rows"] - len(y),
        results=results,
        selected=selected,
        test=metrics(head, normalized[test], y[test]),
        actor_changed=False,
        native_samples_added=0,
    )
    (args.lane / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
