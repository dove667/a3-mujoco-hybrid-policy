"""Build exact pre-action count supervision from complete grouped native rollouts."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_lines(path):
    if path.exists():
        with path.open() as stream:
            yield from stream
    else:
        with gzip.open(Path(str(path) + ".gz"), "rt") as stream:
            yield from stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    config = json.loads((args.study / "config.json").read_text())
    output = args.study / "data"
    if output.exists():
        raise FileExistsError("Preserve prior supervised data")
    lane = Path(config["collection"])
    summary = json.loads((lane / "summary.json").read_text())
    if (
        summary["status"] != "complete"
        or summary["native_completed"] != 48
        or (lane / "status").read_text().strip() != "0"
        or not json.loads((lane / "gpu-lease-released.json").read_text())["released"]
    ):
        raise ValueError("Require complete48 and closed collection process")
    if digest(lane / "plan.json") != config["collection_plan_sha256"]:
        raise ValueError("Collection plan changed")
    for name in ["source-check-end.log", "model-check-end.log"]:
        value = (lane / name).read_text()
        if not value.strip() or "FAILED" in value:
            raise ValueError("Collection integrity check failed")
    train = set(config["training_groups"])
    validation = set(config["validation_groups"])
    if train & validation or train | validation != set(range(12)):
        raise ValueError("Require a disjoint complete initial-context split")
    rows = []
    evidence = []
    split_seeds = {"train": set(), "validation": set()}
    cases = json.loads((lane / "plan.json").read_text())["cases"]
    if len(cases) != 48 or len({r["id"] for r in cases}) != 48:
        raise ValueError("Expected the complete unique case set")
    for case in cases:
        folder = lane / case["id"]
        native = json.loads((folder / "native-report.json").read_text())
        episode = native["episodes"][0]
        run = native["run"]
        if (
            len(native["episodes"]) != 1
            or episode["seed"] != case["seed"]
            or run["max_steps"] != 12000
            or run["episodes"] != 1
            or run["workers"] != 1
            or run["protocol"] != "course-v1"
            or run["protocol_sources_changed_during_run"]
            or run["git_commit"] != "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
            or episode["max_score"] != 20
        ):
            raise ValueError("Unexpected native source protocol")
        group = int(case["training_group"].split("-", 1)[0])
        split = "train" if group in train else "validation"
        split_seeds[split].add(episode["seed"])
        frames = {
            r["step"]: r
            for r in map(
                json.loads,
                (folder / "frames/public-frames.jsonl").read_text().splitlines(),
            )
        }
        images = {
            step: folder / "frames" / frame["images"]["front"]
            for step, frame in frames.items()
        }
        final_step = episode["steps"] - 1
        images.setdefault(final_step, folder / "last-front.jpg")
        phases = {}
        motor_count = 0
        for step, line in enumerate(
            text_lines(folder / "frames/executed-actions.jsonl")
        ):
            motor = json.loads(line)
            if step in images:
                phases[step] = motor["executed_phase"]
            if step in frames:
                for key, field in [
                    ("observation.eef_pose", "eef_pose_public"),
                    ("observation.force", "force_public"),
                ]:
                    np.testing.assert_array_equal(frames[step][key], motor[field])
            motor_count += 1
        if motor_count != episode["steps"]:
            raise ValueError("Motor count differs from native outcome")
        labels = {}
        count = None
        seen = 0
        sha = hashlib.sha256()
        with gzip.open(folder / "process/process.jsonl.gz", "rb") as stream:
            for line in stream:
                sha.update(line)
                record = json.loads(line)
                if record["event"] == "reset":
                    count = record["initial_target_count"]
                    continue
                if record["event"] != "step":
                    continue
                if record["native_step"] != seen or count is None:
                    raise ValueError("Native process step alignment failed")
                if seen in images:
                    labels[seen] = count
                count = record["target_count"]
                seen += 1
        receipt = json.loads((folder / "process/summary.json").read_text())
        if (
            seen != episode["steps"]
            or count != episode["score"]
            or sha.hexdigest() != receipt["uncompressed_sha256"]
            or set(labels) != set(images)
        ):
            raise ValueError(
                "Native count labels, archive hash or frame coverage differ"
            )
        for step, image in sorted(images.items()):
            rows.append(
                {
                    "input": {"front_rgb": str(image)},
                    "image_sha256": digest(image),
                    "label_offline": {"native_valid_target_count": int(labels[step])},
                    "metadata": {
                        "split": split,
                        "seed": episode["seed"],
                        "context": case["id"],
                        "group": case["training_group"],
                        "step": step,
                        "capacity": 20,
                        "phase": phases[step],
                        "final_public_image": step == final_step,
                        "timing": "before action t equals after action t-1; reset count at0",
                    },
                }
            )
        evidence.append(
            {
                "case": case["id"],
                "native_sha256": digest(folder / "native-report.json"),
                "process_uncompressed_sha256": sha.hexdigest(),
                "images": len(images),
            }
        )
    if split_seeds["train"] & split_seeds["validation"]:
        raise ValueError("Initial seed leaked across splits")
    output.mkdir()
    samples = output / "samples.jsonl"
    samples.write_text("".join(json.dumps(r) + "\n" for r in rows))
    statistics = {}
    for split in split_seeds:
        subset = [r for r in rows if r["metadata"]["split"] == split]
        statistics[split] = {
            "frames": len(subset),
            "seeds": sorted(split_seeds[split]),
            "counts": dict(
                Counter(r["label_offline"]["native_valid_target_count"] for r in subset)
            ),
            "full20_frames": sum(
                r["label_offline"]["native_valid_target_count"] == 20 for r in subset
            ),
        }
    report = {
        "status": "complete",
        "episodes": 48,
        "samples_sha256": digest(samples),
        "splits": statistics,
        "input_contract": "Only existing front RGB paths; metadata and native count remain outside image features",
        "evidence": evidence,
        "image_bytes_copied": 0,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "complete", "splits": statistics}), flush=True)


if __name__ == "__main__":
    main()
