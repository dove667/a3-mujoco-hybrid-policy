"""Compare two classifier learning rates on complete seed-disjoint progress data."""

import json
import subprocess
from collections import Counter
from pathlib import Path

import torch
from native_case_closure import digest
from progress_distribution import GeometryCountDistribution, summarize_distribution
from progress_feature_transform import normalize_progress_features
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261128


@torch.inference_mode()
def evaluate(model, features, labels, present, selection):
    logits = model(features[selection])
    truth = labels[selection].long()
    active = present[selection].bool()
    summary = summarize_distribution(logits)
    probability = summary["probability"][active]
    truth_active = truth[active]
    modal = summary["modal_count"][active]
    expectation = summary["expected_count"][active]
    confidence = summary["modal_probability"][active]
    empty = truth_active == 0
    high = confidence >= 0.9
    return {
        "targets": int(active.sum()),
        "nll": float(F.cross_entropy(logits[active], truth_active)),
        "expected_count_mae": float((expectation - truth_active).abs().mean()),
        "modal_count_mae": float((modal - truth_active).abs().float().mean()),
        "modal_accuracy": float((modal == truth_active).float().mean()),
        "true_empty": int(empty.sum()),
        "false_nonempty_modal": int((empty & (modal > 0)).sum()),
        "nonempty_expected_mae": float(
            (expectation[~empty] - truth_active[~empty]).abs().mean()
        ),
        "high_confidence_targets": int(high.sum()),
        "high_confidence_errors": int((high & (modal != truth_active)).sum()),
        "true_class_probability_mean": float(
            probability.gather(1, truth_active[:, None]).mean()
        ),
    }


def main():
    directory = ROOT / "experiments/2026-11-28-progress-count-full100-r1"
    if (directory / "result.json").exists():
        raise FileExistsError("Preserve the completed trial")
    subprocess.run(
        ["sha256sum", "-c", str(directory / "inputs.sha256")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    plan = json.loads((directory / "plan.json").read_text())
    cache = torch.load(plan["feature_cache"], map_location="cpu", weights_only=True)
    corpus = json.loads(Path(plan["corpus"]).read_text())
    raw = cache["features"][cache["train"]]
    deviation = raw.std(0)
    normalization = {
        "feature_mean": raw.mean(0),
        "feature_scale": deviation.clamp_min(1e-3),
        "active_features": deviation >= 1e-3,
        "encoder_path": corpus["encoder_path"],
        "encoder_sha256": corpus["encoder_sha256"],
    }
    torch.set_num_threads(4)
    features = normalize_progress_features(
        cache["features"],
        normalization["feature_mean"],
        normalization["feature_scale"],
        normalization["active_features"],
    )
    train = cache["train"]
    present = cache["present"]
    truth = cache["contained"]
    if not torch.equal(truth, truth.round()) or truth.min() < 0 or truth.max() > 20:
        raise ValueError("Geometry count labels outside supported range")
    train_ids = train.nonzero().flatten()
    totals = truth[train].sum(-1).int().tolist()
    histogram = Counter(totals)
    weights = torch.tensor([1 / histogram[n] for n in totals], dtype=torch.float32)
    results = []
    for learning_rate in plan["learning_rates"]:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        model = GeometryCountDistribution()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.01
        )
        folder = directory / f"lr{learning_rate}"
        folder.mkdir()
        best_score = float("inf")
        best, curve = None, []
        for step in range(plan["steps"] + 1):
            if step % 200 == 0:
                model.eval()
                validation = evaluate(model, features, truth, present, ~train)
                curve.append({"step": step, "validation": validation})
                if validation["nll"] < best_score:
                    best_score = validation["nll"]
                    best = {"step": step, "validation": validation}
                    torch.save(
                        {
                            "head": model.state_dict(),
                            "feature_mean": normalization["feature_mean"],
                            "feature_scale": normalization["feature_scale"],
                            "active_features": normalization["active_features"],
                            "feature_clip": 8.0,
                            "step": step,
                            "learning_rate": learning_rate,
                            "encoder_path": normalization["encoder_path"],
                            "encoder_sha256": normalization["encoder_sha256"],
                            "corpus_sha256": digest(Path(plan["corpus"])),
                            "labels": "contained geometry only",
                        },
                        folder / "best.pt",
                    )
                print(json.dumps({"lr": learning_rate, **curve[-1]}), flush=True)
                model.train()
            if step == plan["steps"]:
                break
            index = train_ids[
                torch.multinomial(
                    weights, plan["batch_size"], replacement=True, generator=generator
                )
            ]
            logits = model(features[index])
            labels = truth[index].long()
            active = present[index].bool()
            # CE rewards exact counts; CDF loss preserves ordering for neighbouring counts.
            exact = F.cross_entropy(logits[active], labels[active])
            predicted_cdf = logits[active].softmax(-1).cumsum(-1)
            target_cdf = F.one_hot(labels[active], 21).float().cumsum(-1)
            loss = exact + (predicted_cdf - target_cdf).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        results.append({"learning_rate": learning_rate, "best": best, "curve": curve})
    selected = min(results, key=lambda r: r["best"]["validation"]["nll"])
    (directory / "selected.pt").hardlink_to(
        directory / f"lr{selected['learning_rate']}" / "best.pt"
    )
    result = {
        "status": "complete",
        "scope": "Complete100-world development data plus3 training-only failure replays; no actor integration",
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "learning_rates": plan["learning_rates"],
        "selected_lr": selected["learning_rate"],
        "selected": selected["best"],
        "results": results,
        "selected_checkpoint_sha256": digest(directory / "selected.pt"),
        "validity_predicted": False,
        "actor_integrated": False,
        "adopted": False,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}))


if __name__ == "__main__":
    main()
