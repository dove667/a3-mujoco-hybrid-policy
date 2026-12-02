"""Calibrate an empirical count-error margin and audit insufficient-count alarms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from target_count_model import TargetCountModel
from train_count_model import evaluate, load_images, read_rows


def audit(rows, prediction, margin):
    upper = prediction.numpy() + margin
    labels = np.array([row["label_offline"]["native_valid_target_count"] for row in rows])
    capacities = np.array([row["metadata"].get("capacity", 20) for row in rows])
    phases = {}
    for row, estimate, label in zip(rows, prediction.numpy(), labels, strict=True):
        phase = row["metadata"].get("phase", "synthetic")
        entry = phases.setdefault(phase, {"absolute_errors": [], "covered": []})
        entry["absolute_errors"].append(abs(float(estimate) - int(label)))
        entry["covered"].append(abs(float(estimate) - int(label)) <= margin)
    by_quota = {}
    for quota in [5, 10, 15, 20]:
        eligible = capacities >= quota
        alarm = (upper < quota) & eligible
        enough = labels >= quota
        by_quota[str(quota)] = {
            "eligible_frames": int(eligible.sum()), "alarms": int(alarm.sum()),
            "false_alarms_when_enough": int((alarm & enough).sum()),
            "true_insufficient": int((alarm & ~enough).sum()),
            "insufficient_frames": int((eligible & ~enough).sum()),
        }
    return {
        "interval_coverage": float(np.mean(abs(prediction.numpy() - labels) <= margin)),
        "quotas": by_quota,
        "phase_metrics": {
            phase: {"frames": len(values["covered"]),
                    "mae": float(np.mean(values["absolute_errors"])),
                    "interval_coverage": float(np.mean(values["covered"]))}
            for phase, values in phases.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = TargetCountModel()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"])
    synthetic = [row for row in read_rows(args.synthetic / "samples.jsonl")
                 if row["metadata"]["split"] == "validation"]
    real = [row for row in read_rows(args.real / "samples.jsonl")
            if row["metadata"]["split"] == "validation"]
    synthetic_tensors = load_images(synthetic)
    _, synthetic_prediction, _ = evaluate(model, synthetic_tensors)
    _, real_prediction, _ = evaluate(model, load_images(real))
    residuals = abs(synthetic_prediction.numpy() - synthetic_tensors[1].numpy())
    margin = float(np.quantile(residuals, .95, method="higher"))
    report = {
        "scope": "Offline empirical calibration; no actor changes or native-pass result",
        "calibration": "95th-percentile absolute residual on synthetic validation only",
        "error_margin_cookies": margin,
        "limitation": "Same validation selected model; real one-seed domain differs, no formal coverage guarantee",
        "synthetic": audit(synthetic, synthetic_prediction, margin),
        "real_diagnostic": audit(real, real_prediction, margin),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
