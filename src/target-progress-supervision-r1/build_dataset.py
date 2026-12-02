"""Align recorded public target images with exact offline native-count labels."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("contact_replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refuse to overwrite an existing dataset")
    plan = json.loads((args.audit / "plan.json").read_text())
    contexts = [
        (case["id"], Path(case["source"]), args.audit / case["id"] / "summary.json",
         "train" if case["split"] == "audit_train" else "validation")
        for case in plan["cases"]
    ]
    contact = args.contact_replay / "labels/summary.json"
    source = Path(json.loads(contact.read_text())["source"])
    contexts.append(("contact-r2-gaps-validation", source, contact, "validation"))
    rows, guards = [], {}
    for context, source, summary_path, split in contexts:
        summary = json.loads(summary_path.read_text())
        if summary["max_wrist_error"] != 0 or summary["max_force_error"] != 0:
            raise ValueError(f"Replay not exact: {context}")
        case_path = source / "case.json"
        case = json.loads(case_path.read_text())
        if case["seed"] not in {376002121, 372355644}:
            raise ValueError("Pilot uses only the preregistered development seeds")
        timeline = {row["step"]: row for row in summary["timeline"]}
        frame_path = source / "frames/public-frames.jsonl"
        frames = [json.loads(line) for line in frame_path.read_text().splitlines()]
        selected = [(row["step"], source / "frames" / row["images"]["front"])
                    for row in frames if row["step"] in timeline]
        native = json.loads((source / "native-report.json").read_text())
        full_steps = native["episodes"][0]["steps"]
        last_image = source / "last-front.jpg"
        if summary["steps"] == full_steps and last_image.exists():
            step = full_steps - 1
            if step not in {item[0] for item in selected}:
                selected.append((step, last_image))
        for step, image in selected:
            count = int(timeline[step]["target_count"])
            if not 0 <= count <= 20:
                raise ValueError("Count outside the pilot model range")
            guards[str(image)] = digest(image)
            rows.append({
                "input": {"front_rgb": str(image.resolve())},
                "label_offline": {"native_valid_target_count": count},
                "metadata": {"context": context, "split": split, "seed": case["seed"],
                             "task": case["task"], "step": step,
                             "phase": timeline[step]["phase"]},
            })
        for path in [summary_path, case_path, frame_path, source / "native-report.json"]:
            guards[str(path.resolve())] = digest(path)
    train_seeds = {row["metadata"]["seed"] for row in rows if row["metadata"]["split"] == "train"}
    validation_seeds = {row["metadata"]["seed"] for row in rows if row["metadata"]["split"] == "validation"}
    if train_seeds & validation_seeds:
        raise ValueError("Train/validation seed overlap")
    statistics = {}
    for split in ["train", "validation"]:
        subset = [row for row in rows if row["metadata"]["split"] == split]
        statistics[split] = {
            "frames": len(subset),
            "contexts": sorted({row["metadata"]["context"] for row in subset}),
            "seeds": sorted({row["metadata"]["seed"] for row in subset}),
            "count_histogram": dict(sorted(collections.Counter(
                row["label_offline"]["native_valid_target_count"] for row in subset
            ).items())),
        }
    args.output.mkdir(parents=True)
    (args.output / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (args.output / "inputs.sha256").write_text(
        "".join(f"{sha}  {path}\n" for path, sha in sorted(guards.items()))
    )
    report = {
        "scope": "Offline supervised pilot dataset; no actor change or native pass sample",
        "actor_feature": "Saved public front RGB only; labels and metadata are separate",
        "limitations": ["Only2x10", "One initialization seed on each side",
                        "Temporally correlated frames", "Saved JPEG images"],
        "statistics": statistics,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
