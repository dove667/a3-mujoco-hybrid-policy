"""Measure how source occupancy can narrow the feasible pinch location."""

import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def previous_physics(trace, frame):
    if frame <= 0:
        raise ValueError("Expected a post-reset learner state")
    with trace.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] == frame - 1:
                return row["after"]
    raise ValueError(f"Missing source label frame {frame} in {trace}")


def next_contiguous(mask, count):
    for first in range(len(mask) - count + 1):
        if all(mask[first:first + count]):
            return list(range(first, first + count))
    return []


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parent
    target_eval = load(directory / "pinch-target-natural-validation.json")["vision-0350"]["cases"]
    wrist_by_seed = {case["seed"]: case for case in target_eval}
    rows = []
    for audit in sorted((directory / "natural-source-lift-clips").glob("*/audit.json")):
        evidence = load(audit)
        seed = evidence["seed"]
        report_path = Path(evidence["source_report"])
        report_path = report_path if report_path.is_absolute() else root / report_path
        report = load(report_path)
        trace = report_path.parent / "trace" / f"seed_{seed}" / "trace.jsonl"
        state = previous_physics(trace, evidence["handoff_step"])
        observed_group = next_contiguous(state["cookies_in_source_mask"][:20], 5)
        expert_group = evidence["second_payload_lifted_ids"]
        expected = report["episodes"][0]["randomization"]["cookie_positions"]
        reset_xy = np.asarray(expected)[expert_group, :2].mean(axis=0)
        live_xy = np.asarray(state["cookie_positions"])[expert_group, :2].mean(axis=0)
        wrist_xy = np.asarray(wrist_by_seed[seed]["target_xyz_m"][:2])
        previous_ids = [idx for idx, inside in enumerate(state["cookies_in_target_mask"]) if inside]
        if previous_ids != evidence["first_payload_retained_ids"]:
            raise ValueError(f"Target identities changed at seed {seed}")
        rows.append({
            "seed": seed, "profile": evidence["profile"], "expert_lifted_ids": expert_group,
            "first_available_contiguous_ids": observed_group,
            "group_matched": observed_group == expert_group,
            "oracle_reset_group_center_xy_m": reset_xy.tolist(),
            "oracle_live_group_center_xy_m": live_xy.tolist(),
            "pinch_wrist_xy_m": wrist_xy.tolist(),
        })
    for row in rows:
        others = [item for item in rows if item["seed"] != row["seed"]]
        actual = np.asarray(row["pinch_wrist_xy_m"])
        for fields in ("oracle_reset_group_center_xy_m", "oracle_live_group_center_xy_m"):
            calibration = np.median(
                [np.asarray(item["pinch_wrist_xy_m"]) - np.asarray(item[fields]) for item in others], axis=0
            )
            estimated = np.asarray(row[fields]) + calibration
            row[f"{fields}_calibrated_error_mm"] = float(1000 * np.linalg.norm(estimated - actual))
    output = {
        "cases": rows,
        "matched_first_group_count": sum(row["group_matched"] for row in rows),
        "scope": "oracle occupancy/scene geometry, with leave-one-seed-out tool center correction",
    }
    destination = directory / "occupancy-geometry-audit.json"
    destination.with_suffix(".tmp").write_text(json.dumps(output, indent=2) + "\n")
    destination.with_suffix(".tmp").replace(destination)


if __name__ == "__main__":
    main()
