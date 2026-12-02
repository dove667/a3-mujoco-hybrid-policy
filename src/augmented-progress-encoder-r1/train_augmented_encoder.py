"""Compare retained and balanced supervision with matched trainable visual encoders."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from audit_public_process import read_preserved_bytes
from dynamic_progress_model import ARCHITECTURE, count_loss, warm_model
from native_case_closure import digest
from progress_distribution import summarize_distribution
from torch.nn import functional as F


def load_corpus(plan):
    corpus = json.loads(Path(plan["corpus"]).read_text())
    cache = torch.load(plan["features"], map_location="cpu", weights_only=True)
    rows = corpus["rows"]
    splits = {}
    for row in rows:
        metadata = row["metadata"]
        splits.setdefault(metadata["seed"], set()).add(metadata["split"])
    if (any(len(value) != 1 for value in splits.values())
            or set(splits) & set(plan["excluded_new_evaluation_seeds"])):
        raise ValueError("Global seed split or evaluation exclusion violated")
    truth = torch.tensor([row["offline_labels"]["contained"] for row in rows])
    present = torch.tensor([row["offline_labels"]["present"] for row in rows])
    train = torch.tensor([row["metadata"]["split"] == "train" for row in rows])
    if (not torch.equal(truth, cache["contained"]) or not torch.equal(present, cache["present"])
            or not torch.equal(train, cache["train"])
            or not torch.equal(truth, truth.round()) or truth.min() < 0 or truth.max() > 20):
        raise ValueError("Frozen labels or row order differ")
    images = []
    for row in rows:
        views = []
        for camera in ["front", "left_wrist"]:
            raw = read_preserved_bytes(Path(row["public_inputs"][camera]))
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR),
                               cv2.COLOR_BGR2RGB)
            views.append(torch.from_numpy(cv2.resize(rgb, (128, 96)).copy()).permute(2, 0, 1))
        images.append(torch.cat(views))
    return torch.stack(images), truth.long(), present.bool(), train, cache["features"][:, -1:]


@torch.inference_mode()
def evaluate(model, images, probability_two, truth, present, ids, device):
    predictions = []
    model.eval()
    for index in ids.split(128):
        predictions.append(model(
            images[index].to(device).float() / 255, probability_two[index].to(device)).cpu())
    logits = torch.cat(predictions)
    labels, active = truth[ids], present[ids]
    selected = logits[active]
    actual = labels[active]
    summary = summarize_distribution(logits)
    mode = summary["modal_count"][active]
    expectation = summary["expected_count"][active]
    confidence = summary["modal_probability"][active]
    nonmultiple = actual.remainder(5) != 0
    result = {
        "targets": int(active.sum()), "nll": float(F.cross_entropy(selected, actual)),
        "modal_accuracy": float((mode == actual).float().mean()),
        "modal_mae": float((mode - actual).abs().float().mean()),
        "expected_mae": float((expectation - actual).abs().mean()),
        "false_nonempty": int(((mode > 0) & (actual == 0)).sum()),
        "nonmultiple_targets": int(nonmultiple.sum()),
        "nonmultiple_correct": int(((mode == actual) & nonmultiple).sum()),
        "confident_targets": int((confidence >= .9).sum()),
        "confident_correct": int(((confidence >= .9) & (mode == actual)).sum()),
    }
    return result, logits


def train(directory):
    plan = json.loads((directory / "plan.json").read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("This registered image-training experiment requires allocated CUDA")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    images, truth, present, train_mask, probability_two = load_corpus(plan)
    cache = torch.load(plan["features"], map_location="cpu", weights_only=True)
    augmented = cache["augmented"]
    validation_domains = {
        "retained": (~train_mask & ~augmented).nonzero().flatten(),
        "augmented": (~train_mask & augmented).nonzero().flatten(),
    }
    validation_ids = (~train_mask).nonzero().flatten()
    
    initial = torch.load(plan["initial_head"], map_location="cpu", weights_only=True)
    if initial["corpus_sha256"] != digest(Path(plan["warm_corpus"])):
        raise ValueError("Warm head was fitted on a different frozen corpus")
    device = torch.device("cuda")
    results = []
    for mode in plan["modes"]:
        training = train_mask if mode == "augmented" else train_mask & ~augmented
        train_ids = training.nonzero().flatten()
        totals = truth[train_ids].sum(-1).tolist()
        histogram = Counter(totals)
        weights = torch.tensor([1 / histogram[n] for n in totals])
        for rate in plan["learning_rates"]:
            folder = directory / f"{mode}-lr{rate}"
            folder.mkdir(exist_ok=False)
            torch.manual_seed(plan["seed"])
            generator = torch.Generator().manual_seed(plan["seed"])
            model = warm_model(plan["initial_head"], train_encoder=True).to(device)
            groups = [{"params": model.head.parameters(), "lr": rate}]
            groups.append({"params": model.encoder.parameters(), "lr": rate * .1})
            optimizer = torch.optim.AdamW(groups, weight_decay=.01)
            best, curve = None, []
            for step in range(plan["steps"] + 1):
                if step % plan["evaluation_interval"] == 0:
                    metrics, logits = evaluate(model, images, probability_two, truth, present,
                                               validation_ids, device)
                    domains = {
                        name: evaluate(model, images, probability_two, truth, present,
                                       ids, device)[0]
                        for name, ids in validation_domains.items()
                    }
                    metrics["selection"] = [
                        sum(domains[name][key] for name in domains) / 2
                        for key in ["modal_mae", "nll"]
                    ]
                    curve.append({"step": step, "validation": metrics, "domains": domains})
                    if best is None or tuple(metrics["selection"]) < tuple(best["validation"]["selection"]):
                        best = curve[-1]
                        torch.save({
                            "architecture": ARCHITECTURE,
                            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                            "initial_head_path": plan["initial_head"],
                            "initial_head_sha256": digest(Path(plan["initial_head"])),
                            "encoder_path": initial["encoder_path"], "encoder_sha256": initial["encoder_sha256"],
                            "mode": mode, "learning_rate": rate, "step": step,
                            "corpus_sha256": digest(Path(plan["corpus"])),
                            "model_inputs": "Public front/left-wrist RGB and frozen RGB cardinality output only",
                        }, folder / "best.pt")
                        np.savez_compressed(folder / "validation.npz", logits=logits.numpy(),
                                            labels=truth[validation_ids].numpy(), present=present[validation_ids].numpy())
                    print(json.dumps({"mode": mode, "lr": rate, **curve[-1]}), flush=True)
                    model.train()
                if step == plan["steps"]:
                    break
                index = train_ids[torch.multinomial(weights, plan["batch_size"],
                                                   replacement=True, generator=generator)]
                logits = model(images[index].to(device).float() / 255, probability_two[index].to(device))
                loss = count_loss(logits, truth[index].to(device), present[index].to(device))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite count training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            result = {"mode": mode, "learning_rate": rate, "best": best, "curve": curve,
                      "checkpoint": str(folder / "best.pt"), "sha256": digest(folder / "best.pt")}
            (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            results.append(result)
            del optimizer, model
            torch.cuda.empty_cache()
    selected = min(results, key=lambda row: tuple(row["best"]["validation"]["selection"]))
    (directory / "selected.pt").hardlink_to(Path(selected["checkpoint"]))
    result = {
        "status": "complete", "results": results, "selected": selected,
        "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "allocated_gpu_uuid": os.environ["A3_EVAL_GPU_UUID"],
        "actor_integrated": False, "adopted": False,
        "scope": "Retained physical replay and balanced forward-only data;globally seed-disjoint;no actor integration"}
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "results"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    train(parser.parse_args().directory.resolve())
