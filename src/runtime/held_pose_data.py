"""Keep model inputs separate from offline pose labels and collection metadata."""

import json
from pathlib import Path

import numpy as np

PUBLIC_SHAPES = {"observation.state": 16, "observation.eef_pose": 14, "observation.force": 18}
FEATURE_SIZE = 56


def public_features(row):
    public = row["public"]
    derived = row.get("derived_public", {})
    if set(public) != set(PUBLIC_SHAPES) or set(derived) != {"grasp_reference_eef"}:
        raise ValueError("Unexpected field in model input namespace")
    values = []
    for name, size in PUBLIC_SHAPES.items():
        array = np.asarray(public[name], dtype=np.float32)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid public input: {name}")
        values.append(array)
    reference = derived["grasp_reference_eef"]
    if reference is None:
        values.extend((np.zeros(7, dtype=np.float32), np.zeros(1, dtype=np.float32)))
    else:
        reference = np.asarray(reference, dtype=np.float32)
        if reference.shape != (7,) or not np.isfinite(reference).all():
            raise ValueError("Invalid publicly captured grasp reference")
        values.extend((reference, np.ones(1, dtype=np.float32)))
    result = np.concatenate(values)
    if result.shape != (FEATURE_SIZE,):
        raise ValueError("Public input feature size changed")
    return result


def pose_labels(row):
    labels = row["labels_offline"]
    center = np.asarray(labels["center_tool"], dtype=np.float32)
    rotation = np.asarray(labels["rotation_tool"], dtype=np.float32)
    if (center.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(center).all()
            or not np.isfinite(rotation).all() or np.linalg.norm(center) > .10
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("Invalid offline rigid-body pose")
    if labels["count"] != len(labels["indices"]) or not 1 <= labels["count"] <= 10:
        raise ValueError("Invalid offline group identity")
    return center, rotation


def read_contexts(root, *, require_complete=True):
    root = Path(root)
    manifest = json.loads((root / "frozen-contexts.json").read_text())
    if require_complete and not (root / "summary.json").is_file():
        raise ValueError("Collection is incomplete; do not train on a moving dataset")
    seed_splits = {}
    samples, coverage = [], []
    for case in manifest["cases"]:
        if seed_splits.setdefault(case["seed"], case["split"]) != case["split"]:
            raise ValueError("A context seed crosses data splits")
        directory = root / "contexts" / case["name"]
        path = directory / "samples.jsonl"
        text = path.read_text() if path.is_file() else ""
        lines = text.splitlines()
        if not require_complete and text and not text.endswith("\n"):
            lines = lines[:-1]
        rows = [json.loads(line) for line in lines]
        coverage.append({"context": case["name"], "task": case["task"], "split": case["split"],
                         "source_column": case["column"], "samples": len(rows)})
        for row in rows:
            if row["seed"] != case["seed"] or row["profile"] != "advanced" or row["prompt"] != "Fill the target box.":
                raise ValueError("Context provenance differs from the frozen case")
            public_features(row)
            pose_labels(row)
            samples.append((case, directory, row))
    return samples, coverage
