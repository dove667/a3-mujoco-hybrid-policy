"""Distinguish changed initial scenes from bounded one-level image encoding noise."""

import json
import gzip
from pathlib import Path

import cv2
import numpy as np


def initial_observation(folder):
    path = Path(folder) / "frames/public-frames.jsonl"
    try:
        stream = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        stream = gzip.open(str(path) + ".gz", "rt", encoding="utf-8")
    with stream:
        row = json.loads(stream.readline())
    if row["step"] != 0:
        raise ValueError("Missing initial public observation")
    return row


# Upstream completed-episode metadata appends these fields after the rollout.
FINAL_METADATA_FIELDS = frozenset(
    {
        "cookies_in_target",
        "cookies_in_source",
        "target_column_counts",
        "grasp_reports",
        "final_expert_phase",
    }
)


def initialization_metadata(episode):
    return {
        key: value
        for key, value in episode["randomization"].items()
        if key not in FINAL_METADATA_FIELDS
    }


def compare_initializations(reference_folder, folder):
    reference_folder, folder = Path(reference_folder), Path(folder)
    reference, candidate = (
        initial_observation(reference_folder),
        initial_observation(folder),
    )
    left = json.loads((reference_folder / "native-report.json").read_text())[
        "episodes"
    ][0]
    right = json.loads((folder / "native-report.json").read_text())["episodes"][0]
    if (
        initialization_metadata(left) != initialization_metadata(right)
        or left["seed"] != right["seed"]
    ):
        raise ValueError("Same-group native initialization metadata differs")
    public_keys = [key for key in reference if key.startswith("observation.")]
    if set(public_keys) != {key for key in candidate if key.startswith("observation.")}:
        raise ValueError("Same-group public state keys differ")
    for key in public_keys:
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError("Same-group initial public robot/EEF/force state differs")
    if candidate["images"].keys() != reference["images"].keys():
        raise ValueError("Same-group camera set differs")
    images = {}
    for camera in reference["images"]:
        a = cv2.imread(str(reference_folder / "frames" / reference["images"][camera]))
        b = cv2.imread(str(folder / "frames" / candidate["images"][camera]))
        if a is None or b is None or a.shape != b.shape:
            raise ValueError("Missing or incompatible initial camera image")
        delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
        maximum = int(delta.max())
        fraction = float(np.count_nonzero(delta) / delta.size)
        if maximum > 2 or fraction > 0.001:
            raise ValueError("Initial RGB difference exceeds bounded encoding noise")
        images[camera] = {
            "maximum_level_difference": maximum,
            "changed_channel_fraction": fraction,
            "changed_channels": int(np.count_nonzero(delta)),
            "shape": list(a.shape),
        }
    return {
        "native_seed_initialization_metadata_exact": True,
        "ignored_final_metadata_fields": sorted(FINAL_METADATA_FIELDS),
        "public_robot_eef_force_exact": True,
        "RGB_rounding_tolerance": {
            "maximum_levels": 2,
            "maximum_changed_channel_fraction": 0.001,
        },
        "cameras": images,
    }
