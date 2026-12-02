"""Compare a public source-plane hypothesis with the frozen pose network offline."""

import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from a3_dual_arm_sim.config import SimConfig
from grid_runtime import SourceGridReader
from source_plane_geometry import source_plane_center


def errors(rows):
    return {
        "samples": len(rows),
        "source_plane_accepted": sum(r["accepted"] for r in rows),
        "legacy_median_mm": float(np.median([r["legacy_error_mm"] for r in rows])),
        "proposed_median_mm": float(np.median([r["proposed_error_mm"] for r in rows])),
        "legacy_p90_mm": float(np.quantile([r["legacy_error_mm"] for r in rows], 0.9)),
        "proposed_p90_mm": float(np.quantile([r["proposed_error_mm"] for r in rows], 0.9)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    reader = SourceGridReader(args.weights)
    height = SimConfig().cookie_transfer.cookie_model_z_m
    samples = [json.loads(line) for line in (args.dataset / "samples.jsonl").read_text().splitlines()]
    endpoints, inputs = {}, {}
    for row in samples:
        source = row["source"]
        if source in endpoints:
            continue
        observation = {}
        images = []
        for camera in ("front", "left_wrist"):
            path = Path(source) / "frames" / ("0000-" + camera + ".jpg")
            observation["observation.images." + camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            images.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        endpoints[source] = reader.read(observation)
        inputs[source] = images
    results = []
    for row in samples:
        estimate = source_plane_center(
            endpoints[row["source"]], row["derived_public"]["grasp_reference_eef"], height,
        )
        predicted = np.asarray(row["prediction_center_tool"])
        proposed, metadata = estimate if estimate is not None else (predicted, None)
        actual = np.asarray(row["labels_offline"]["center_tool"])
        columns = {int(index) // 20 + 1 for index in row["labels_offline"]["indices"]}
        results.append({
            "case": row["case"], "split": row["split"], "step": row["step"],
            "accepted": estimate is not None, "source_plane_center_tool": proposed.tolist(),
            "legacy_error_mm": float(np.linalg.norm(predicted - actual) * 1000),
            "proposed_error_mm": float(np.linalg.norm(proposed - actual) * 1000),
            "public_inference": metadata, "offline_actual_source_columns": sorted(columns),
        })
    report = {
        "scope": "Offline81-frame hypothesis test;no actor change or native pass claim",
        "fallback": "Use unchanged legacy estimate on rejection;all samples stay in denominator",
        "inputs": "Initial RGB source-grid endpoints,public grasp EEF,nominal cookie height and jaw CAD",
        "nominal_height": height,
        "by_case": {name: errors([r for r in results if r["case"] == name])
                    for name in sorted({r["case"] for r in results})},
        "by_split": {split: errors([r for r in results if r["split"] == split])
                     for split in sorted({r["split"] for r in results})},
        "weights": str(args.weights),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "samples_sha256": hashlib.sha256((args.dataset / "samples.jsonl").read_bytes()).hexdigest(),
        "initial_images": inputs,
        "source_endpoints": {name: value.tolist() for name, value in endpoints.items()},
        "rows": results,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["by_case"], indent=2))


if __name__ == "__main__":
    main()
