"""Compare retained and augmented count supervision with identical frozen RGB features."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from dynamic_progress_model import count_loss
from native_case_closure import digest
from progress_distribution import GeometryCountDistribution
from progress_feature_transform import normalize_progress_features
from train_geometry_distribution import evaluate


def domain_masks(train, augmented, mode):
    training = train if mode == "augmented" else train & ~augmented
    return {
        "training": training,
        "retained": ~train & ~augmented,
        "augmented": ~train & augmented,
    }


def selection_key(metrics):
    return tuple(
        sum(metrics[domain][key] for domain in ["retained", "augmented"]) / 2
        for key in ["modal_count_mae", "nll"]
    )


def train(directory):
    plan = json.loads((directory / "plan.json").read_text())
    if (directory / "result.json").exists():
        raise FileExistsError("Preserve completed training")
    if shutil.disk_usage(directory).free < plan["minimum_free_gib"] * 1024**3:
        raise RuntimeError("Below user disk floor")
    subprocess.run(["sha256sum", "-c", str(directory / "inputs.sha256")],
                   check=True, stdout=subprocess.DEVNULL)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cache = torch.load(plan["features"], map_location="cpu", weights_only=True)
    initial = torch.load(plan["initial_head"], map_location="cpu", weights_only=True)
    features = normalize_progress_features(
        cache["features"], initial["feature_mean"], initial["feature_scale"],
        initial["active_features"], initial["feature_clip"])
    truth, present = cache["contained"].long(), cache["present"].bool()
    results = []
    for mode in plan["modes"]:
        masks = domain_masks(cache["train"], cache["augmented"], mode)
        train_ids = masks["training"].nonzero().flatten()
        totals = truth[train_ids].sum(-1).tolist()
        histogram = Counter(totals)
        weights = torch.tensor([1 / histogram[n] for n in totals])
        for rate in plan["learning_rates"]:
            folder = directory / f"{mode}-lr{rate}"
            folder.mkdir(exist_ok=False)
            torch.manual_seed(plan["seed"])
            generator = torch.Generator().manual_seed(plan["seed"])
            model = GeometryCountDistribution()
            model.load_state_dict(initial["head"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
            best_key, best, curve = None, None, []
            for step in range(plan["steps"] + 1):
                if step % plan["evaluation_interval"] == 0:
                    model.eval()
                    metrics = {domain: evaluate(model, features, truth, present, masks[domain])
                               for domain in ["retained", "augmented"]}
                    key = selection_key(metrics)
                    row = {"step": step, "validation": metrics, "selection": list(key)}
                    curve.append(row)
                    if best_key is None or key < best_key:
                        best_key, best = key, row
                        saved = {key: initial[key] for key in [
                            "feature_mean", "feature_scale", "active_features",
                            "feature_clip", "encoder_path", "encoder_sha256"]}
                        saved.update(head=model.state_dict(), step=step, learning_rate=rate,
                                     corpus_sha256=digest(Path(plan["corpus"])),
                                     training_mode=mode, actor_integrated=False)
                        torch.save(saved, folder / "best.pt")
                        with torch.inference_mode():
                            logits = model(features[~cache["train"]]).numpy()
                        np.savez_compressed(
                            folder / "validation.npz", logits=logits,
                            labels=truth[~cache["train"]].numpy(),
                            present=present[~cache["train"]].numpy(),
                            augmented=cache["augmented"][~cache["train"]].numpy())
                    print(json.dumps({"mode": mode, "lr": rate, **row}), flush=True)
                    model.train()
                if step == plan["steps"]:
                    break
                ids = train_ids[torch.multinomial(weights, plan["batch_size"],
                                                  replacement=True, generator=generator)]
                loss = count_loss(model(features[ids]), truth[ids], present[ids])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            result = {"mode": mode, "learning_rate": rate, "best": best, "curve": curve,
                      "checkpoint": str(folder / "best.pt"), "sha256": digest(folder / "best.pt")}
            (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            results.append(result)
    selected = min(results, key=lambda row: tuple(row["best"]["selection"]))
    (directory / "selected.pt").hardlink_to(Path(selected["checkpoint"]))
    result = {"status": "complete", "results": results, "selected": selected,
              "actor_integrated": False, "adopted": False, "device": "cpu",
              "scope": "Frozen encoder data-only development ablation"}
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    train(parser.parse_args().directory.resolve())
