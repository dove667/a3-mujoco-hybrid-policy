"""Measure the frozen balanced visual model on previously unused390M reset images."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from prefill_context_runtime import PrefillContextReader
from audit_initial_routes import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    cohort = root / "checks/upright-course140-final-r1.json"
    data = json.loads(cohort.read_text())
    references = next(value for value in data.values()
                      if isinstance(value, list) and value and isinstance(value[0], dict)
                      and "native_report" in value[0])
    checkpoint = root / "experiments/2026-11-26-prefill-context-training-r2/model/selected.pt"
    torch.set_num_threads(2)
    reader = PrefillContextReader(checkpoint)
    rows = []
    for reference in references:
        report_path = root / reference["native_report"]
        if digest(report_path) != reference["native_sha256"]:
            raise ValueError("Native label source changed")
        report = json.loads(report_path.read_text())
        folder = report_path.parent
        with (folder / "frames/public-frames.jsonl").open() as stream:
            frame = json.loads(stream.readline())
        if frame["step"] != 0:
            raise ValueError("Require actual reset image")
        path = folder / "frames" / frame["images"]["front"]
        image = np.asarray(Image.open(path).convert("RGB"))
        # Capacity was inferred from the same public reset observation in the frozen episode.
        trace_path = folder / "policy-trace.json"
        if trace_path.exists():
            trace = json.loads(trace_path.read_text())
        else:
            with gzip.open(str(trace_path) + ".gz", "rt") as stream:
                trace = json.load(stream)
        capacity = next(row["capacity"] for row in trace
                        if row.get("event") == "unified_visual_initial_plan")
        prediction = reader.read({"observation.images.front": image}, capacity)
        scenario = report["episodes"][0]["randomization"].get("scenario") or {}
        counts = scenario.get("initial_target_counts", [0])
        column = scenario.get("prefilled_target_column")
        label = 0 if sum(counts) == 0 else column if sum(counts) == 5 and column in (1, 2) else 3
        rows.append({"id": reference["id"], "prediction": prediction,
                     "label_offline": label, "front_rgb": str(path), "image_sha256": digest(path)})
    half = [row for row in rows if row["label_offline"] in (1, 2)]
    other = [row for row in rows if row["label_offline"] == 3]
    empty = [row for row in rows if row["label_offline"] == 0]
    def routes(items):
        return sum(row["prediction"]["occupied_column"] is not None for row in items)
    summary = {"frames": len(rows), "empty": {"frames": len(empty), "false_routes": routes(empty)},
               "other": {"frames": len(other), "false_routes": routes(other)},
               "half": {"frames": len(half), "correct_routes": sum(
                   row["prediction"]["occupied_column"] == row["label_offline"] for row in half),
                   "wrong_routes": sum(row["prediction"]["occupied_column"] is not None
                       and row["prediction"]["occupied_column"] != row["label_offline"] for row in half)},
               "checkpoint_sha256": digest(checkpoint), "source_sha256": digest(Path(__file__)),
               "scope": "Frozen R2 first evaluation on independent390M reset images;139 native frames, one original construction error has no frame",
               "actor_integrated": False, "native_policy_gain_measured": False}
    (args.output / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
