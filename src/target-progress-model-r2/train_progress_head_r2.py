"""Compare two CPU count-head learning rates on a fixed, seed-disjoint pilot."""

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import torch
from native_case_closure import digest
from progress_count_model import ProgressHead
from progress_feature_transform import normalize_progress_features
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261128


@torch.inference_mode()
def metrics(head, features, probability_two, contained, valid, present, selected):
    prediction_c, prediction_v = head(features[selected], probability_two[selected])
    truth_c, truth_v = contained[selected], valid[selected]
    active = present[selected].bool()
    positive = active & (truth_c > 0)
    if not active.any():
        return None
    return {
        "contained_mae": float((prediction_c - truth_c).abs()[active].mean()),
        "valid_mae": float((prediction_v - truth_v).abs()[active].mean()),
        "contained_rounded_accuracy": float(
            (prediction_c.round() == truth_c)[active].float().mean()
        ),
        "valid_rounded_accuracy": float(
            (prediction_v.round() == truth_v)[active].float().mean()
        ),
        "nonempty_valid_mae": float((prediction_v - truth_v).abs()[positive].mean())
        if positive.any()
        else None,
        "present_targets": int(active.sum()),
    }


def main():
    experiment = ROOT / "experiments/2026-11-28-progress-count-head-pilot-r2"
    if (experiment / "result.json").exists():
        raise FileExistsError("Preserve completed training")
    subprocess.run(
        ["sha256sum", "-c", str(experiment / "inputs.sha256")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    corpus = json.loads((experiment / "corpus.json").read_text())
    cache = torch.load(
        experiment / "features.pt", map_location="cpu", weights_only=True
    )
    torch.set_num_threads(4)
    train = cache["train"]
    raw = cache["features"]
    mean = raw[train].mean(0)
    deviation = raw[train].std(0)
    active_features = deviation >= 1e-3
    scale = deviation.clamp_min(1e-3)
    features = normalize_progress_features(raw, mean, scale, active_features)
    probability_two = raw[:, -1]
    train_ids = train.nonzero().flatten()
    totals = cache["contained"][train].sum(-1).round().int().tolist()
    histogram = Counter(totals)
    weights = torch.tensor([1 / histogram[x] for x in totals], dtype=torch.float32)
    domains = sorted({r["metadata"]["domain"] for r in corpus["rows"]})
    results = []
    for learning_rate in (0.001, 0.0003):
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        head = ProgressHead()
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=learning_rate, weight_decay=0.01
        )
        folder = experiment / f"lr{learning_rate}"
        folder.mkdir()
        best_score, best = float("inf"), None
        curve = []
        for step in range(2001):
            if step % 200 == 0:
                head.eval()
                validation = metrics(
                    head,
                    features,
                    probability_two,
                    cache["contained"],
                    cache["valid"],
                    cache["present"],
                    ~train,
                )
                score = validation["contained_mae"] + validation["valid_mae"]
                point = {
                    "step": step,
                    "validation": validation,
                    "selection_score": score,
                }
                curve.append(point)
                if score < best_score:
                    best_score = score
                    best = {
                        "step": step,
                        "validation": validation,
                        "selection_score": score,
                    }
                    torch.save(
                        {
                            "head": head.state_dict(),
                            "feature_mean": mean,
                            "feature_scale": scale,
                            "active_features": active_features,
                            "feature_clip": 8.0,
                            "encoder_path": corpus["encoder_path"],
                            "encoder_sha256": corpus["encoder_sha256"],
                            "learning_rate": learning_rate,
                            "step": step,
                            "corpus_sha256": digest(experiment / "corpus.json"),
                        },
                        folder / "best.pt",
                    )
                print(json.dumps({"lr": learning_rate, **point}), flush=True)
                head.train()
            if step == 2000:
                break
            index = train_ids[
                torch.multinomial(weights, 128, replacement=True, generator=generator)
            ]
            prediction_c, prediction_v = head(features[index], probability_two[index])
            mask = cache["present"][index] + 0.1 * (1 - cache["present"][index])
            loss = F.smooth_l1_loss(
                prediction_c / 20, cache["contained"][index] / 20, reduction="none"
            ) + F.smooth_l1_loss(
                prediction_v / 20, cache["valid"][index] / 20, reduction="none"
            )
            loss = (loss * mask).sum() / mask.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        head.load_state_dict(saved["head"])
        head.eval()
        domain_metrics = {}
        for domain in domains:
            selected = ~train & torch.tensor(
                [r["metadata"]["domain"] == domain for r in corpus["rows"]]
            )
            domain_metrics[domain] = metrics(
                head,
                features,
                probability_two,
                cache["contained"],
                cache["valid"],
                cache["present"],
                selected,
            )
        result = {
            "learning_rate": learning_rate,
            "best": best,
            "validation_domains": domain_metrics,
            "curve": curve,
            "checkpoint": str(folder / "best.pt"),
            "train_metrics": metrics(
                head,
                features,
                probability_two,
                cache["contained"],
                cache["valid"],
                cache["present"],
                train,
            ),
        }
        results.append(result)
        (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    chosen = min(results, key=lambda r: r["best"]["selection_score"])
    os.link(chosen["checkpoint"], experiment / "selected.pt")
    result = {
        "status": "complete",
        "scope": "Partial-data CPU frozen-encoder pilot; no actor integration or benchmark gain claim",
        "seed": SEED,
        "batch_size": 128,
        "steps_per_lr": 2000,
        "learning_rates": [0.001, 0.0003],
        "head_parameters": sum(p.numel() for p in ProgressHead().parameters()),
        "frozen_visual_encoder": corpus["encoder_path"],
        "normalization": "Training-variable features only, clip8 standard deviations",
        "training_active_features": int(active_features.sum()),
        "selected_lr": chosen["learning_rate"],
        "selected_step": chosen["best"]["step"],
        "selected_validation": chosen["best"]["validation"],
        "selected_validation_domains": chosen["validation_domains"],
        "results": results,
        "train_rows": int(train.sum()),
        "validation_rows": int((~train).sum()),
        "global_split": "Original seed groups; all snapshots at one time, images only",
        "metadata_not_actor_input": ["seed", "task", "offline physics"],
        "checkpoint_sha256": digest(experiment / "selected.pt"),
        "adopted": False,
    }
    (experiment / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    subprocess.run(
        ["sha256sum", "-c", str(experiment / "inputs.sha256")],
        check=True,
        stdout=subprocess.DEVNULL,
    )


if __name__ == "__main__":
    main()
