"""Compare matched joint and active-only orientation fine-tuning on reset RGB."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path
import time

import cv2
import torch

from balanced_occupancy_loss import balanced_presence_loss
from conditional_upright_loss import masked_orientation_loss
from occupancy_labels import offline_source_mask
from train_source_occupancy import load_data
from upright_grid_labels import offline_available_upright
from wide_occupancy_model import ARCHITECTURE, make_model

THRESHOLDS = (.9, .95, .98, .99, .995, .999, .9995)


def prepare(roots):
    banks = {}
    for split, (images, _, rows) in load_data(roots).items():
        labels = torch.stack([
            torch.from_numpy(offline_available_upright(row["reset_metadata"])) for row in rows
        ]).float()
        active = torch.stack([
            torch.from_numpy(offline_source_mask(row["reset_metadata"])) for row in rows
        ]).float()
        banks[split] = images, labels, active, rows
    return banks


def objective(mode, logits, labels, active):
    if mode == "conditional":
        return masked_orientation_loss(logits, labels, active)
    return balanced_presence_loss(logits, labels)


@torch.inference_mode()
def predict(model, images, device):
    model.eval()
    return torch.cat([model(chunk.to(device)).cpu() for chunk in images.split(32)])


def window_metrics(scores, presence, labels, threshold):
    accepted = ((scores >= threshold) & (presence >= .95)).reshape(-1, 4, 20)
    accepted = accepted.unfold(2, 5, 1).all(-1)
    truth = labels.bool().reshape(-1, 4, 20).unfold(2, 5, 1).all(-1)
    false = accepted & ~truth
    return {
        "accepted": int(accepted.sum()), "false_accepts": int(false.sum()),
        "contexts_with_accept": int(accepted.flatten(1).any(1).sum()),
        "contexts_with_false_accept": int(false.flatten(1).any(1).sum()),
    }


def train_condition(banks, initial, mode, rate, output, device):
    torch.manual_seed(26112601)
    generator = torch.Generator().manual_seed(26112602)
    model = make_model().to(device)
    model.load_state_dict(initial, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, active, _ = banks["train"]
    best = None
    curve = []
    started = time.monotonic()
    for step in range(1, 2001):
        model.train()
        indices = torch.randint(len(images), (32,), generator=generator)
        brightness = .8 + .4 * torch.rand((32, 1, 1, 1), generator=generator)
        inputs = (images[indices] * brightness).clamp(0, 1).to(device)
        loss = objective(mode, model(inputs), labels[indices].to(device), active[indices].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = banks["validation"]
            logits = predict(model, validation[0], device)
            score = float(objective(mode, logits, validation[1], validation[2]))
            row = {
                "step": step, "train_loss": float(loss.detach().cpu()),
                "validation_objective": score, "elapsed_seconds": time.monotonic() - started,
            }
            curve.append(row)
            if best is None or score < best[0]:
                best = score, step, {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            print(json.dumps({"mode": mode, "rate": rate, **row}), flush=True)
    model.load_state_dict(best[2])
    path = output / f"{mode}-lr{rate}-batch32.pt"
    target = (
        "upright_given_source_active_3deg_v1" if mode == "conditional"
        else "active_and_tilt_at_most_3deg_v1"
    )
    torch.save({
        "architecture": ARCHITECTURE, "weights": best[2], "step": best[1],
        "target_name": target, "mode": mode, "rate": rate, "batch": 32,
        "input_contract": "front+left_wrist RGB; unchanged resized128x96 six-channel inputs",
        "output_contract": "80 conditional upright logits" if mode == "conditional" else "80 joint active/upright logits",
        "optimizer_state_saved": False,
    }, path)
    logits = predict(model, banks["validation"][0], device)
    result = {
        "mode": mode, "rate": rate, "checkpoint": str(path), "best_step": best[1],
        "validation_objective": best[0], "curve": curve,
    }
    return result, logits.sigmoid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--presence-checkpoint", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    banks = prepare(args.data)
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"]
    presence_model = make_model().to(device)
    presence_model.load_state_dict(
        torch.load(args.presence_checkpoint, map_location="cpu", weights_only=True)["weights"]
    )
    presence_validation = predict(presence_model, banks["validation"][0], device).sigmoid()
    candidates = []
    eligible = []
    for mode in ("joint", "conditional"):
        for rate in (.0001, .0003):
            result, scores = train_condition(banks, initial, mode, rate, args.output, device)
            calibration = {
                str(t): window_metrics(scores, presence_validation, banks["validation"][1], t)
                for t in THRESHOLDS
            }
            result["validation_windows"] = calibration
            candidates.append(result)
            for threshold in THRESHOLDS:
                metric = calibration[str(threshold)]
                if metric["false_accepts"] == 0 and metric["contexts_with_accept"] >= 180:
                    eligible.append({
                        "checkpoint": result["checkpoint"], "mode": mode, "rate": rate,
                        "threshold": threshold, "validation": metric,
                    })
            (args.output / "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    selected = max(
        eligible,
        key=lambda row: (
            row["validation"]["contexts_with_accept"], row["validation"]["accepted"],
            row["threshold"],
        ),
        default=None,
    )
    report = {
        "conditions": candidates, "selected": selected, "actor_adopted": False,
        "initial_checkpoint": str(args.checkpoint),
        "presence_checkpoint": str(args.presence_checkpoint),
        "selection": "Validation zero false five-windows with >=180 contexts, then maximum covered contexts/windows; test selected model once",
        "data_splits": {name: len(bank[0]) for name, bank in banks.items()},
        "scope": "Offline RGB classifier experiment; no policy success estimate",
        "torch_version": torch.__version__, "device": torch.cuda.get_device_name(0),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    }
    if selected is not None:
        saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
        torch.save(saved, args.output / "selected.pt")
        model = make_model().to(device)
        model.load_state_dict(saved["weights"])
        test_scores = predict(model, banks["test"][0], device).sigmoid()
        test_presence = predict(presence_model, banks["test"][0], device).sigmoid()
        report["selected_test"] = window_metrics(
            test_scores, test_presence, banks["test"][1], selected["threshold"]
        )
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "conditions"}), flush=True)


if __name__ == "__main__":
    main()
