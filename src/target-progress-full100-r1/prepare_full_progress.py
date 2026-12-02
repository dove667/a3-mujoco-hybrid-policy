"""Freeze all completed progress observations for a bounded CPU head-training pilot."""

import json
from datetime import UTC, datetime
from pathlib import Path

import cv2
import torch
from audit_public_process import read_preserved_bytes
from native_case_closure import digest
from progress_count_model import FrozenProgressVisual
from target_scene_model import public_rgb_tensor

ROOT = Path(__file__).resolve().parents[2]


def record(images, labels, metadata):
    paths = {k: str(Path(images[k]).resolve()) for k in ("front", "left_wrist")}
    if any(
        not Path(p).is_file() or not Path(p).is_relative_to(ROOT)
        for p in paths.values()
    ):
        raise ValueError("RGB path outside this research project")
    contained, valid, present = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    if len(labels["targets"]) != labels["instance_count"]:
        raise ValueError("Target instance labels differ")
    for index, target in enumerate(labels["targets"]):
        contained[index] = float(target["contained_count"])
        valid[index] = float(target["valid_count"])
        present[index] = 1.0
        if not 0 <= valid[index] <= contained[index] <= 80:
            raise ValueError("Invalid count supervision")
    return {
        "public_inputs": paths,
        "offline_labels": {
            "contained": contained,
            "valid": valid,
            "present": present,
        },
        "metadata": metadata,
    }


def prepare():
    output = ROOT / "experiments/2026-11-28-progress-count-full100-r1"
    if output.exists():
        raise FileExistsError(output)
    snapshots = [
        ROOT / "experiments/2026-11-28-target-progress-dataset-r2",
        ROOT / "experiments/2026-11-28-target-progress-terminal100-r1",
    ]
    rows, references = [], set()
    first_plan = json.loads((snapshots[0] / "plan.json").read_text())
    split_map = first_plan["seed_splits"]
    for folder in snapshots:
        plan = json.loads((folder / "plan.json").read_text())
        if plan["seed_splits"] != split_map:
            raise ValueError("Progress collections use different global seed splits")
        references.add(folder / "plan.json")
    if any(json.loads((folder / "status.json").read_text())["completed"] != 100 for folder in snapshots):
        raise ValueError("Require both complete100-world collections")
    failure_folder = ROOT / "experiments/2026-11-28-progress-failure-labels3-r1"
    split_map["1876755004"] = "train"
    references.add(failure_folder / "plan.json")
    source_cases = sorted((snapshots[0] / "cases").glob("*.json"))
    source_cases.extend(sorted((failure_folder / "cases").glob("*.json")))
    if len(source_cases) != 103:
        raise ValueError("Expected100 source cases plus3 selected sparse failure cases")
    terminal_cases = sorted((snapshots[1] / "receipts").glob("*.json"))
    for path in source_cases:
        data = json.loads(path.read_text())
        if data["status"] != "complete" or data["public_eef_force_error"] != [0, 0]:
            raise ValueError("Progress replay is not exact/complete")
        frames_path = Path(data["public_frames_path"])
        frames = {
            r["step"]: r
            for r in (
                json.loads(s)
                for s in read_preserved_bytes(frames_path).decode().splitlines()
            )
        }
        references.add(path)
        for sample in data["samples"]:
            frame = frames[sample["frame_step"]]
            if frame["images"] != sample["images"]:
                raise ValueError("Progress image timestamp differs")
            images = {
                k: Path(data["source"]) / "frames" / frame["images"][k]
                for k in ("front", "left_wrist")
            }
            rows.append(
                record(
                    images,
                    sample["offline_labels"],
                    {
                        **data["metadata"],
                        "episode_id": data["episode_id"],
                        "frame_step": sample["frame_step"],
                        "domain": "native-retained",
                    },
                )
            )
    terminal_plan = json.loads((snapshots[1] / "plan.json").read_text())
    cases = {c["id"]: c for c in terminal_plan["cases"]}
    for path in terminal_cases:
        data = json.loads(path.read_text())
        if data["status"] != "complete" or data["public_eef_force_error"] != [0, 0]:
            raise ValueError("Terminal replay is not exact/complete")
        result_path = Path(data["output_directory"]) / "result.json"
        if digest(result_path) != data["result_sha256"]:
            raise ValueError("Terminal result differs")
        references.update((path, result_path))
        images = {r["camera"]: Path(r["path"]) for r in data["terminal_images"]}
        for item in data["terminal_images"]:
            if digest(Path(item["path"])) != item["sha256"]:
                raise ValueError("Terminal image differs")
        case = cases[data["id"]]
        rows.append(
            record(
                images,
                data["offline_labels"],
                {
                    "seed": case["seed"],
                    "task": case["task"],
                    "split": case["split"],
                    "episode_id": case["id"],
                    "frame_step": "terminal",
                    "domain": "software-terminal",
                },
            )
        )
    for row in rows:
        if row["metadata"]["split"] != split_map[str(row["metadata"]["seed"])]:
            raise ValueError("Metadata seed and split differ")
    train = torch.tensor([r["metadata"]["split"] == "train" for r in rows])
    if train.sum() < 16 or (~train).sum() < 8:
        raise ValueError("Insufficient split coverage for a pilot")
    encoder_path = (
        ROOT
        / "experiments/2026-11-27-target-scene-supervision-r2/model/lr0.0003/selected.pt"
    )
    output.mkdir()
    corpus = {
        "scope": "Complete100-world development data plus3 training-only sparse failure replays;100 terminal observations; no closed-loop claim",
        "created_utc": datetime.now(UTC).isoformat(),
        "rows": rows,
        "source_current_cases": len(source_cases),
        "source_terminal_cases": len(terminal_cases),
        "encoder_path": str(encoder_path),
        "encoder_sha256": digest(encoder_path),
        "model_inputs": "Front and left-wrist RGB only; encoder-derived target-count probability",
        "excluded_inputs": ["seed", "task", "offline physical state/counts"],
        "native_evaluation_samples_added": 0,
    }
    (output / "corpus.json").write_text(json.dumps(corpus, indent=2) + "\n")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    visual = FrozenProgressVisual(encoder_path)
    features = []
    for begin in range(0, len(rows), 32):
        tensors = []
        for row in rows[begin : begin + 32]:
            observation = {
                "observation.images." + k: cv2.cvtColor(
                    cv2.imread(p), cv2.COLOR_BGR2RGB
                )
                for k, p in row["public_inputs"].items()
            }
            tensors.append(public_rgb_tensor(observation))
        features.append(visual.encode_tensor(torch.stack(tensors)).clone())
    torch.save(
        {
            "features": torch.cat(features),
            "contained": torch.tensor([r["offline_labels"]["contained"] for r in rows]),
            "valid": torch.tensor([r["offline_labels"]["valid"] for r in rows]),
            "present": torch.tensor([r["offline_labels"]["present"] for r in rows]),
            "train": train,
        },
        output / "features.pt",
    )
    references.update(Path(p) for row in rows for p in row["public_inputs"].values())
    references.update(Path(__file__).parent.glob("*.py"))
    references.update((encoder_path, output / "corpus.json", output / "features.pt"))
    (output / "inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(references))
    )
    print(
        json.dumps(
            {
                "experiment": str(output),
                "rows": len(rows),
                "train_rows": int(train.sum()),
                "validation_rows": int((~train).sum()),
                "current_cases": len(source_cases),
                "terminal_cases": len(terminal_cases),
                "new_bytes": sum(
                    p.stat().st_size for p in output.iterdir() if p.is_file()
                ),
            }
        )
    )


if __name__ == "__main__":
    prepare()
