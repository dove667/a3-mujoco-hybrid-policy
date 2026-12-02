"""Admit balanced counterfactual supervision beside immutable retained RGB data."""

import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from audit_public_process import read_preserved_bytes
from native_case_closure import digest
from progress_count_model import FrozenProgressVisual
from target_scene_model import public_rgb_tensor

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/2026-11-29-augmented-progress-corpus-r1"


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source = ROOT / "experiments/2026-11-29-balanced-dynamic-counts-r1"
    parent = ROOT / "experiments/2026-11-28-progress-count-full100-r1"
    if (source / "status").read_text().strip() != "0":
        raise ValueError("Collection supervisor did not close")
    for name in ["inputs.sha256", "execution.sha256"]:
        subprocess.run(["sha256sum", "-c", str(source / name)], check=True, stdout=subprocess.DEVNULL)
    summary = json.loads((source / "summary.json").read_text())
    plan = json.loads((source / "plan.json").read_text())
    if summary["complete"] != 20 or summary["pairs"] != 960:
        raise ValueError("Require all twenty balanced contexts")
    total_bytes = sum(path.stat().st_size for path in source.rglob("*") if path.is_file())
    if total_bytes > 128 * 1024**2:
        raise ValueError("Collection exceeds the declared128MiB bound")
    old = json.loads((parent / "corpus.json").read_text())
    old_cache = torch.load(parent / "features.pt", map_location="cpu", weights_only=True)
    augmented, images, image_hashes = [], [], []
    references = {Path(__file__).resolve(), source / "plan.json", source / "summary.json",
                  parent / "corpus.json", parent / "features.pt", source / "inputs.sha256",
                  source / "execution.sha256"}
    receipts = {row["id"]: row for row in summary["results"]}
    for case in plan["cases"]:
        folder = source / case["id"]
        path = folder / "samples.jsonl"
        if receipts[case["id"]]["samples_sha256"] != digest(path):
            raise ValueError("Context samples changed")
        references.update([path, folder / "receipt.json"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            labels, metadata = row["offline_labels"], row["metadata"]
            if (metadata["seed"] != case["seed"] or metadata["split"] != case["split"]
                    or labels["contained"] != labels["valid"]
                    or len(labels["source_presence80"]) != 80
                    or sum(labels["source_presence80"]) != metadata["source_count"]
                    or metadata["pose_fk_error_m"] > .0005
                    or "llvmpipe" not in metadata["renderer"].lower()):
                raise ValueError("Pose,split or physical labels changed")
            if metadata["pose"] != "neutral" and metadata["pose_provenance"]["source_split"] != case["split"]:
                raise ValueError("Training and validation pose sources mixed")
            observation, hashes = {}, []
            for camera, receipt in row["image_receipts"].items():
                image = Path(receipt["path"])
                if digest(image) != receipt["sha256"]:
                    raise ValueError("Augmented RGB changed")
                raw = read_preserved_bytes(image)
                rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                if rgb.shape != (256, 256, 3):
                    raise ValueError("Public RGB shape differs")
                observation["observation.images." + camera] = rgb
                references.add(image)
                hashes.append(receipt["sha256"])
            augmented.append(row)
            images.append(public_rgb_tensor(observation))
            image_hashes.append(tuple(hashes))
    if len(augmented) != 960:
        raise ValueError("Augmented row count differs")
    pair_splits = {}
    for row, hashes in zip(augmented, image_hashes, strict=True):
        split = row["metadata"]["split"]
        if pair_splits.setdefault(hashes, split) != split:
            raise ValueError("Identical paired RGB across augmentation splits")
    rows = old["rows"] + augmented
    by_seed = {}
    excluded = set()
    for name in ["2026-11-29-joint-full100-paired-r1", "2026-11-29-target-instance-fresh16-r1",
                 "2026-11-29-target-instance-full100-r1"]:
        excluded.update(json.loads((ROOT / "experiments" / name / "plan.json").read_text())["seeds"])
    for row in rows:
        metadata = row["metadata"]
        by_seed.setdefault(metadata["seed"], set()).add(metadata["split"])
    if any(len(value) != 1 for value in by_seed.values()) or set(by_seed) & excluded:
        raise ValueError("Global split or current native evaluation leakage")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    visual = FrozenProgressVisual(Path(old["encoder_path"]))
    features = []
    with torch.inference_mode():
        for begin in range(0, len(images), 32):
            features.append(visual.encode_tensor(torch.stack(images[begin:begin + 32])).clone())
    combined = torch.cat([old_cache["features"], torch.cat(features)])
    OUTPUT.mkdir()
    corpus = {"scope": "Retained physical replay frames plus balanced forward-only data,no new native policy samples",
              "rows": rows, "retained_rows": len(old["rows"]), "augmented_rows": len(augmented),
              "encoder_path": old["encoder_path"], "encoder_sha256": old["encoder_sha256"],
              "excluded_current_evaluation_seeds": sorted(excluded),
              "native_evaluation_samples_added": 0}
    (OUTPUT / "corpus.json").write_text(json.dumps(corpus, indent=2) + "\n")
    cache = {"features": combined,
             "contained": torch.tensor([row["offline_labels"]["contained"] for row in rows]),
             "present": torch.tensor([row["offline_labels"]["present"] for row in rows]),
             "train": torch.tensor([row["metadata"]["split"] == "train" for row in rows]),
             "augmented": torch.tensor([False] * len(old["rows"]) + [True] * len(augmented))}
    torch.save(cache, OUTPUT / "features.pt")
    coverage = {}
    for split in ["train", "validation"]:
        subset = [row for row in rows if row["metadata"]["split"] == split]
        counts = Counter(int(count) for row in subset
                         for count, present in zip(row["offline_labels"]["contained"],
                                                   row["offline_labels"]["present"], strict=True) if present)
        coverage[split] = {"frames": len(subset), "global_seeds": sorted({
            row["metadata"]["seed"] for row in subset}), "target_counts": dict(sorted(counts.items()))}
    audit = {"status": "admitted", "rows": len(rows), "coverage": coverage,
             "new_data_bytes": total_bytes, "RGB_copied": False,
             "source_collection": str(source), "pilot_included": False,
             "all_augmented_targets_valid_and_noncontact": True,
             "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "admission.json").write_text(json.dumps(audit, indent=2) + "\n")
    references.update([OUTPUT / "corpus.json", OUTPUT / "features.pt", Path(old["encoder_path"])])
    (OUTPUT / "inputs.sha256").write_text("".join(
        digest(path) + "  " + str(path) + "\n" for path in sorted(references)))
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
