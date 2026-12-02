"""Seal three completed sparse histories as training-only progress supervision."""

import json
import shutil
from pathlib import Path

from audit_public_process import read_preserved_bytes
from build_progress_dataset import stored_path, write_json
from native_case_closure import digest
from progress_dataset_sampling import sample_public_frames

ROOT = Path(__file__).resolve().parents[2]


def main():
    output = ROOT / "experiments/2026-11-28-progress-failure-labels3-r1"
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(ROOT).free / 2**30 < 51:
        raise RuntimeError("Bounded CPU label job requires51GiB free")
    source_cases = [
        (
            "whole-source-packet-native4-r1",
            "sparse-exact-ten-basic-1420374289-candidate",
        ),
        (
            "whole-source-packet-native4-r1",
            "sparse-exact-ten-basic-1876755004-candidate",
        ),
        (
            "stable-source-packet-native4-r1",
            "2x10-sparse-exact-twenty-basic-1420374289-candidate",
        ),
    ]
    parent = ROOT / "experiments/2026-11-28-target-progress-dataset-r2"
    splits = json.loads((parent / "plan.json").read_text())["seed_splits"]
    cases, references = [], {parent / "plan.json", Path(__file__).resolve()}
    for lane, identity in source_cases:
        folder = ROOT / ("experiments/2026-11-28-" + lane) / identity
        case = json.loads(read_preserved_bytes(folder / "case.json"))
        native = json.loads(read_preserved_bytes(folder / "native-report.json"))[
            "episodes"
        ][0]
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["returncode"] != 0 or native["success"]:
            raise ValueError("Require completed native failure")
        split = splits.get(str(case["seed"]), "train")
        if split != "train":
            raise ValueError("Do not move existing validation seeds into training")
        splits[str(case["seed"])] = split
        frames = [
            json.loads(s)
            for s in read_preserved_bytes(folder / "frames/public-frames.jsonl")
            .decode()
            .splitlines()
        ]
        selected = sample_public_frames(frames)
        for name in (
            "case.json",
            "receipt.json",
            "native-report.json",
            "frames/public-frames.jsonl",
            "frames/executed-actions.jsonl",
        ):
            references.add(stored_path(folder / name))
        for frame in selected:
            for camera in ("front", "left_wrist", "right_wrist"):
                references.add(folder / "frames" / frame["images"][camera])
        cases.append(
            {
                "id": identity,
                "source": str(folder),
                "task": case["task"],
                "seed": case["seed"],
                "split": "train",
                "frame_steps": [r["step"] for r in selected],
            }
        )
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate output identities")
    output.mkdir()
    for name in ("cases", "logs"):
        (output / name).mkdir()
    plan = {
        "scope": "Three selected sparse failures for training-only supervision; selection uses known failure diagnostics",
        "cases": cases,
        "workers": 3,
        "seed_splits": splits,
        "maximum_new_bytes": 1024 * 1024,
        "minimum_free_gib": 51,
        "copies_images": False,
        "native_samples_added": 0,
        "benchmark_scope": "Not a new evaluation. Seed1876755004 becomes training development for future models; previous frozen-model probes remain historical.",
        "sampling": "At most32 chronological existing RGB timestamps, including first and last",
        "input_contract": "Public RGB/proprioception/history only; identity/seed/task are bookkeeping",
        "label_contract": "Offline per-instance geometry and native-valid counts, including physical capacity",
        "goal": "Add partial and tilted placement examples absent from the frozen588 pilot",
    }
    write_json(output / "plan.json", plan)
    references.add(output / "plan.json")
    (output / "source-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(references))
    )
    files = [
        ROOT / "src/target-progress-data-r2/build_progress_dataset.py",
        ROOT / "src/target-progress-data-r1/progress_dataset_sampling.py",
        ROOT / "src/target-progress-data-r1/progress_physics_labels.py",
    ]
    (output / "code-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in files)
    )
    print(
        json.dumps(
            {
                "directory": str(output),
                "cases": len(cases),
                "training_frames": sum(len(c["frame_steps"]) for c in cases),
            }
        )
    )


if __name__ == "__main__":
    main()
