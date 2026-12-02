"""Fine-tune RGB occupancy features to recognize available near-upright cookies."""

import argparse
import json
from pathlib import Path
import cv2
import torch
import train_balanced_occupancy as procedure
from train_source_occupancy import load_data as load_presence_data
from upright_grid_labels import offline_available_upright
from wide_occupancy_model import ARCHITECTURE, make_model

TARGET_NAME = "active_and_tilt_at_most_3deg_v1"


def load_data(roots):
    data = load_presence_data(roots)
    for split, (images, _, rows) in data.items():
        labels = torch.stack([torch.from_numpy(offline_available_upright(row["reset_metadata"]))
                              for row in rows])
        data[split] = images, labels, rows
    return data


def mark_upright_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved.update(target_name=TARGET_NAME, upright_cutoff_degrees=3.,
                 output_contract="80 logits P(source cookie is active and tilt<=3deg), column-major4x20")
    torch.save(saved, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    procedure.make_model = make_model
    procedure.ARCHITECTURE = ARCHITECTURE
    data = load_data(args.data)
    candidates = []
    for rate in (.0001, .0003):
        result = procedure.train(data, args.checkpoint, rate, args.output)
        mark_upright_checkpoint(Path(result["checkpoint"]))
        candidates.append(result)
    selected = min(candidates, key=lambda x: (x["validation"]["balanced_bce"],
                                              x["validation"]["false_present"]))
    saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
    torch.save(saved, args.output / "selected.pt")
    model = make_model()
    model.load_state_dict(saved["weights"], strict=True)
    report = {
        "target_name": TARGET_NAME, "selected": selected, "conditions": candidates,
        "test": procedure.assess(model, data["test"], include_cases=True),
        "interpretation": "false_present means an absent or >3deg tilted cookie was predicted available/upright",
        "selection": "validation per-image balancedBCE then false positive count; selected model tested once",
        "actor_adopted": False,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_rate": selected["rate"], "best_step": selected["best_step"],
                      "test_exact": report["test"]["exact_contexts"],
                      "test_contexts": report["test"]["contexts"],
                      "test_five_windows": report["test"]["windows"]["5@0.95"]}), flush=True)


if __name__ == "__main__":
    main()
