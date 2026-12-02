"""Matched single-target full-image versus public crop count training."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from native_case_closure import digest
from target_crop_count_model_r2 import ARCHITECTURE, TargetCropCount, ordinal_count_loss
from torch.nn import functional as F


def validate_rows(rows, excluded):
    splits = {}
    for row in rows:
        metadata = row["metadata"]
        if metadata["split"] not in {"train", "validation"}:
            raise ValueError("Unknown corpus split")
        splits.setdefault(metadata["seed"], set()).add(metadata["split"])
    if any(len(value) != 1 for value in splits.values()):
        raise ValueError("Global seed crosses train and validation")
    if set(splits) & excluded:
        raise ValueError("An evaluation world entered the count corpus")


def count_metrics(logits, labels):
    probabilities = logits.softmax(-1)
    confidence, prediction = probabilities.max(-1)
    nonmultiple = labels.remainder(5) != 0
    six = labels == 6
    return {
        "targets": len(labels), "nll": float(F.cross_entropy(logits, labels)),
        "modal_accuracy": float((prediction == labels).float().mean()),
        "modal_mae": float((prediction - labels).abs().float().mean()),
        "expected_mae": float(((probabilities * torch.arange(21)).sum(-1) - labels).abs().mean()),
        "nonmultiple_targets": int(nonmultiple.sum()),
        "nonmultiple_correct": int(((prediction == labels) & nonmultiple).sum()),
        "count6_targets": int(six.sum()), "count6_correct": int(((prediction == labels) & six).sum()),
        "false_nonempty": int(((labels == 0) & (prediction > 0)).sum()),
        "confident_targets": int((confidence >= .9).sum()),
        "confident_wrong": int(((confidence >= .9) & (prediction != labels)).sum()),
    }


@torch.inference_mode()
def evaluate(model, images, labels, ids):
    model.eval()
    logits = torch.cat([model(images[index].float() / 255).cpu() for index in ids.split(128)])
    return count_metrics(logits, labels[ids]), logits


def train(lane):
    plan = json.loads((lane / "plan.json").read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("Allocated CUDA required")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    corpus = json.loads(Path(plan["corpus"]).read_text())
    validate_rows(corpus["rows"], set(plan["excluded_evaluation_seeds"]))
    cache = torch.load(plan["cache"], map_location="cpu", weights_only=True)
    labels, training, augmented = cache["count"], cache["train"], cache["augmented"]
    expected = torch.tensor([row["offline_labels"]["contained"][0] for row in corpus["rows"]])
    expected_train = torch.tensor([row["metadata"]["split"] == "train" for row in corpus["rows"]])
    if not torch.equal(labels, expected) or not torch.equal(training, expected_train):
        raise ValueError("Cache labels or split order differ")
    if labels.min() < 0 or labels.max() > 20:
        raise ValueError("Count label outside supported classes")
    ids = training.nonzero().flatten()
    validation = (~training).nonzero().flatten()
    domains = {"retained": (~training & ~augmented).nonzero().flatten(),
               "augmented": (~training & augmented).nonzero().flatten()}
    if any(len(value) == 0 for value in domains.values()):
        raise ValueError("Missing validation domain")
    counts = Counter(labels[ids].tolist())
    weights = torch.tensor([1 / counts[int(n)] for n in labels[ids]])
    results = []
    for view in plan["views"]:
        images = cache[view].to("cuda")
        if images.dtype != torch.uint8 or list(images.shape[1:]) != [3, 128, 96]:
            raise ValueError("Unexpected paired image cache")
        for rate in plan["learning_rates"]:
            folder = lane / f"{view}-lr{rate}"
            folder.mkdir()
            torch.manual_seed(plan["seed"])
            sampler = torch.Generator().manual_seed(plan["seed"])
            augmentation = torch.Generator(device="cuda").manual_seed(plan["seed"])
            model = TargetCropCount().to("cuda")
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
            best, curve = None, []
            for step in range(plan["steps"] + 1):
                if step % plan["evaluation_interval"] == 0:
                    metrics, logits = evaluate(model, images, labels, validation)
                    per_domain = {name: evaluate(model, images, labels, index)[0]
                                  for name, index in domains.items()}
                    key = [sum(row[k] for row in per_domain.values()) / 2
                           for k in ["modal_mae", "nll"]]
                    point = {"step": step, "validation": metrics, "domains": per_domain,
                             "selection": key}
                    curve.append(point)
                    if best is None or tuple(key) < tuple(best["selection"]):
                        best = point
                        torch.save({"architecture": ARCHITECTURE, "model": {
                            k: value.detach().cpu() for k, value in model.state_dict().items()},
                            "view": view, "learning_rate": rate, "step": step,
                            "corpus_sha256": digest(Path(plan["corpus"])),
                            "plan_sha256": digest(lane / "plan.json")},
                            folder / "best.pt")
                        np.savez_compressed(folder / "validation.npz",
                                            logits=logits.numpy(), labels=labels[validation].numpy())
                    print(json.dumps({"view": view, "lr": rate, **point}), flush=True)
                    model.train()
                if step == plan["steps"]:
                    break
                selected = ids[torch.multinomial(weights, plan["batch_size"],
                                                 replacement=True, generator=sampler)]
                batch = images[selected].float() / 255
                gain = .8 + .4 * torch.rand((len(selected), 1, 1, 1), device="cuda",
                                          generator=augmentation)
                bias = -.05 + .1 * torch.rand((len(selected), 1, 1, 1), device="cuda",
                                            generator=augmentation)
                batch = (batch * gain + bias).clamp(0, 1)
                loss = ordinal_count_loss(model(batch), labels[selected].to("cuda"))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite count loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            result = {"view": view, "learning_rate": rate, "best": best, "curve": curve,
                      "checkpoint": str(folder / "best.pt"), "sha256": digest(folder / "best.pt")}
            (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            results.append(result)
            del model, optimizer
            torch.cuda.empty_cache()
        del images
        torch.cuda.empty_cache()
    selected = min(results, key=lambda value: tuple(value["best"]["selection"]))
    (lane / "selected.pt").hardlink_to(Path(selected["checkpoint"]))
    result = {"status": "complete", "results": results, "selected": selected,
              "actor_integrated": False, "adopted": False,
              "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
              "allocated_gpu_uuid": os.environ["A3_EVAL_GPU_UUID"]}
    (lane / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", type=Path)
    train(parser.parse_args().lane.resolve())
