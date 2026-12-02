"""Check public geometry agreement before enabling the learned prefill route."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from evaluate_prefilled_column_transfer import PrefilledTransfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    output = args.audit / "geometry-confirmation.json"
    if output.exists():
        parser.error("Refuse to overwrite a completed geometry audit")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    config = load_config(resource_root() / "configs/cookie_batch.yaml")
    reader = PrefilledTransfer(config, None)
    rows = json.loads((args.audit / "rows.json").read_text())
    for row in rows:
        row["geometry_column"] = None
        row["combined_route"] = False
        if not row["prediction"]["activate_at_p95"]:
            continue
        folder = Path(row["input"]["front_rgb"]).parents[1]
        with (folder / "frames/public-frames.jsonl").open() as stream:
            frame = json.loads(stream.readline())
        observation = {key: np.asarray(value, dtype=np.float32)
                       for key, value in frame.items() if key.startswith("observation.")}
        observation.update({
            "observation.images." + camera:
                np.asarray(Image.open(folder / "frames" / name).convert("RGB"))
            for camera, name in frame["images"].items()})
        reader.selection = {}
        try:
            column = reader.geometry_occupied_column(observation)
            row["geometry_column"] = column
            row["geometry_reading"] = reader.selection
            row["combined_route"] = column == row["prediction"]["occupied_class"]
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            row["geometry_error"] = str(error)
        print(json.dumps({"id": row["id"], "geometry": row["geometry_column"],
                          "combined": row["combined_route"]}), flush=True)
    empty = [row for row in rows if row["label_offline"]["occupied_column_class"] == 0]
    filled = [row for row in rows if row["label_offline"]["occupied_column_class"] in [1, 2]]
    unknown = [row for row in rows if row["label_offline"]["occupied_column_class"] is None]
    summary = {
        "scope": "Public RGB/robot channels and nominal CAD; old330M development audit, no actor change",
        "frames": len(rows),
        "empty_false_routes": sum(row["combined_route"] for row in empty),
        "empty_frames": len(empty),
        "filled_correct_routes": sum(row["combined_route"] and row["geometry_column"] ==
                                    row["label_offline"]["occupied_column_class"] for row in filled),
        "filled_frames": len(filled),
        "unsupported_partial_routes": sum(row["combined_route"] for row in unknown),
        "unsupported_partial_frames": len(unknown),
        "geometry_errors": sum("geometry_error" in row for row in rows),
        "rows": rows,
    }
    output.write_text(json.dumps(summary, indent=2,
        default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}))


if __name__ == "__main__":
    main()
