"""Train small joint-window heads on frozen public-RGB features without test data."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import balanced_occupancy_loss
import occupancy_labels
import occupancy_model
import occupancy_windows
import source_origin_inputs
import wide_occupancy_model

from source_window_probe import select_windows, window_targets

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_features(source, data_roots, inputs):
    model = wide_occupancy_model.make_model()
    model.load_state_dict(
        torch.load(source, map_location="cpu", weights_only=True)["weights"]
    )
    model.eval()
    encoder = model[:-1].eval()
    banks = {}
    for root in data_roots:
        index = root / "episodes.jsonl"
        inputs[str(index)] = digest(index)
        for row in map(json.loads, index.read_text().splitlines()):
            split = row["split"]
            if split not in {"train", "validation"}:
                continue
            if row["status"] != "complete":
                raise ValueError("Incomplete source reset")
            rgb = {}
            for camera in ["front", "left_wrist"]:
                item = row["images"][camera]
                path = root / item["path"]
                if digest(path) != item["sha256"]:
                    raise ValueError("Source RGB changed")
                inputs[str(path)] = item["sha256"]
                rgb[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            mask = occupancy_labels.offline_source_mask(row["reset_metadata"])
            banks.setdefault(split, []).append(
                (
                    source_origin_inputs.rgb_inputs(rgb, "full"),
                    mask,
                    dict(seed=row["seed"], group=row["group"], task=row["task"]),
                )
            )
    result = {}
    with torch.inference_mode():
        for split, rows in banks.items():
            images = torch.stack([r[0] for r in rows])
            features = torch.cat([encoder(x) for x in images.split(32)])
            presence = model[-1](features).sigmoid().numpy()
            mask = np.asarray([r[1] for r in rows], dtype=np.float32)
            result[split] = dict(
                features=features,
                probability=presence,
                mask=mask,
                labels=torch.from_numpy(np.stack([window_targets(r[1]) for r in rows])),
                contexts=[r[2] for r in rows],
            )
    if (
        len(result["train"]["contexts"]) != 1440
        or len(result["validation"]["contexts"]) != 360
        or {r["seed"] for r in result["train"]["contexts"]}
        & {r["seed"] for r in result["validation"]["contexts"]}
    ):
        raise ValueError("Original global source split changed")
    for bank in result.values():
        bank["features"] = bank["features"].clone()
        bank["labels"] = bank["labels"].clone()
    return result


def planner_metrics(probability, bank, parent_plans):
    valid = invalid = accepted = 0
    for i, row in enumerate(bank["contexts"]):
        packets = 4 if row["task"].startswith("2x10") else 2
        plan = parent_plans[i]
        if not plan and packets == 4:
            plan = select_windows(probability[i], packets, 0.95)
        if plan:
            accepted += 1
            correct = all(
                bank["mask"][i, index] for g in plan for index in g["indices"]
            )
            valid += int(correct)
            invalid += int(not correct)
    return dict(
        accepted=accepted, valid=valid, invalid=invalid, utility=valid - 2 * invalid
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    (args.output / "model").mkdir()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    source = (
        ROOT / "experiments/2026-11-26-source-occupancy-training-r4/model/selected.pt"
    )
    source_plan = ROOT / "experiments/2026-11-26-source-occupancy-training-r4/plan.json"
    roots = [Path(p) for p in json.loads(source_plan.read_text())["datasets"]]
    plan = dict(
        scope="Joint five-cookie source-window supervised probe on frozen RGB features",
        source_backbone=str(source),
        source_backbone_sha256=digest(source),
        rates=[0.001, 0.003],
        steps=1000,
        batch_size=64,
        weight_decay=0.01,
        data_roots=[str(p) for p in roots],
        splits=["train", "validation"],
        actor_inputs="Public front+left RGB features only; source IDs are offline labels",
        loss="Per-image class-balanced joint64 BCE",
        validation_utility="valid complete plans minus2*invalid complete plans",
        runtime_scope="Use joint plans only when original.95 large four-packet plan unavailable; preserve original small/two-packet plans",
        selection="Validation utility, valid plans, fewer invalid plans, then BCE; test not read",
        actor_changed=False,
    )
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    modules = [
        balanced_occupancy_loss,
        occupancy_labels,
        occupancy_model,
        occupancy_windows,
        source_origin_inputs,
        wide_occupancy_model,
    ]
    paths = [
        Path(__file__),
        Path(__file__).with_name("source_window_probe.py"),
        source,
        source_plan,
    ]
    paths.extend(Path(m.__file__) for m in modules)
    paths.extend([args.output / "plan.json", source.parent / "results.json"])
    inputs = {str(p.resolve()): digest(p) for p in paths}
    banks = load_features(source, roots, inputs)
    train, val = banks["train"], banks["validation"]
    torch.save(
        {k: {name: value for name, value in bank.items()} for k, bank in banks.items()},
        args.output / "feature-bank.pt",
    )
    mean = train["features"].mean(0)
    scale = train["features"].std(0).clamp_min(0.1)
    tx = ((train["features"] - mean) / scale).clamp(-10, 10)
    vx = ((val["features"] - mean) / scale).clamp(-10, 10)
    parent = [
        occupancy_windows.select_disjoint_windows(
            p, 4 if r["task"].startswith("2x10") else 2, 0.95
        )
        for p, r in zip(val["probability"], val["contexts"], strict=True)
    ]
    baseline = planner_metrics(np.zeros((360, 64)), val, parent)
    old = json.loads((source.parent / "results.json").read_text())["selected"][
        "validation"
    ]["bce"]
    actual = float(
        F.binary_cross_entropy(
            torch.from_numpy(val["probability"]), torch.from_numpy(val["mask"])
        )
    )
    if abs(actual - old) > 1e-5:
        raise ValueError(
            "Frozen feature input differs from original validation pipeline"
        )
    candidates = []
    for rate in plan["rates"]:
        torch.manual_seed(28112819)
        head = nn.Linear(256, 64)
        optimizer = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=0.01)
        generator = torch.Generator().manual_seed(28112820)
        best = None
        curve = []
        started = time.monotonic()
        for step in range(1, 1001):
            index = torch.randint(len(tx), (64,), generator=generator)
            loss = balanced_occupancy_loss.balanced_presence_loss(
                head(tx[index]), train["labels"][index]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100:
                continue
            with torch.inference_mode():
                logits = head(vx)
                probability = logits.sigmoid().numpy()
                bce = float(F.binary_cross_entropy_with_logits(logits, val["labels"]))
            metrics = planner_metrics(probability, val, parent)
            rank = (metrics["utility"], metrics["valid"], -metrics["invalid"], -bce)
            row = dict(
                step=step,
                loss=float(loss.detach()),
                validation_bce=bce,
                **metrics,
                elapsed_seconds=time.monotonic() - started,
            )
            curve.append(row)
            print(json.dumps(dict(rate=rate, **row)), flush=True)
            if best is None or rank > best[0]:
                best = (rank, copy.deepcopy(head.state_dict()), row)
        checkpoint = dict(
            architecture="source_joint_window_linear256x64_r1",
            weights=best[1],
            feature_mean=mean,
            feature_scale=scale,
            source_backbone=str(source),
            source_backbone_sha256=plan["source_backbone_sha256"],
            step=best[2]["step"],
            rate=rate,
            output_contract="column-major4x16 five-position window logits",
            input_contract="Frozen public front+left RGB wide256 features; no IDs or task metadata",
            split_seeds={
                k: sorted({r["seed"] for r in b["contexts"]}) for k, b in banks.items()
            },
        )
        path = args.output / "model" / f"lr{rate}.pt"
        torch.save(checkpoint, path)
        candidates.append(
            dict(
                rate=rate, checkpoint=str(path), rank=best[0], best=best[2], curve=curve
            )
        )
    selected = max(candidates, key=lambda c: c["rank"])
    saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
    torch.save(saved, args.output / "model/selected.pt")
    summary = dict(
        status="complete",
        baseline=baseline,
        candidates=candidates,
        selected=selected,
        nomination=selected["best"]["utility"] > baseline["utility"],
        validation_contexts=360,
        train_contexts=1440,
        test_read=False,
        actor_changed=False,
        source_weights_changed=digest(source) != plan["source_backbone_sha256"],
    )
    if summary["source_weights_changed"]:
        raise ValueError("Source model changed")
    (args.output / "model/results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (args.output / "inputs.sha256").write_text(
        "".join(v + "  " + k + "\n" for k, v in sorted(inputs.items()))
    )
    print(
        json.dumps(
            dict(
                baseline=baseline,
                selected=selected["best"],
                nomination=summary["nomination"],
            )
        )
    )


if __name__ == "__main__":
    main()
