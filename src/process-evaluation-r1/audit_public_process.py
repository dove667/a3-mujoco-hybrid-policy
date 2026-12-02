"""Compare public motion/contact process measures for the four video replay pairs."""

from collections import Counter
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_preserved_bytes(path):
    """Read native text directly from its original path or lossless gzip archive."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        with gzip.open(str(path) + ".gz", "rb") as stream:
            return stream.read()


def summarize(folder):
    native = json.loads((folder / "native-report.json").read_text())["episodes"][0]
    path = folder / "frames/executed-actions.jsonl"
    raw_actions = read_preserved_bytes(path)
    rows = [json.loads(line) for line in raw_actions.splitlines()]
    if len(rows) != native["steps"]:
        raise ValueError("Motor process length differs from native result")
    phases = [row.get("executed_phase") for row in rows]
    counts = Counter(phases)
    runs = Counter(
        phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]
    )
    xyz = np.asarray([row["eef_pose_public"][:3] for row in rows])
    force = np.asarray([row["force_public"] for row in rows])
    moving = np.asarray([p in {"LIFT", "TRANSPORT", "PLACE"} for p in phases])
    low = moving & (force[:, 12:14].min(-1) < 0.1)
    trace = json.loads(read_preserved_bytes(folder / "policy-trace.json"))
    last = next(
        (
            row
            for row in reversed(trace)
            if row.get("event") == "public_controller_readout"
        ),
        None,
    )
    reports = {r["batch_index"]: r for r in (last or {}).get("batch_reports", [])}
    if last is not None and last.get("current_report"):
        reports[last["current_report"]["batch_index"]] = last["current_report"]
    return {
        "case": str(folder),
        "pass": native["success"],
        "score": native["score"],
        "steps": len(rows),
        "simulated_seconds": len(rows) / 20,
        "eef_path_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
        "peak_fingertip_force_n": float(force[:, 12:14].max()),
        "peak_wrist_force_norm_n": float(np.linalg.norm(force[:, :3], axis=1).max()),
        "low_tactile_frames_in_lift_transport_place": int(low.sum()),
        "source_close_attempts": runs["CLOSE"],
        "recovery_runs": runs["RECOVER_PATH"],
        "recovery_frames": sum(
            counts[p] for p in counts if p and p.startswith("RECOVER")
        ),
        "source_alignment_frames": sum(
            counts[p]
            for p in [
                "LOCAL_ALIGN",
                "ALIGN_APPROACH",
                "ALIGN_OBSERVE",
                "ALIGN_RETURN",
                "XY_COARSE",
            ]
        ),
        "transport_frames": counts["TRANSPORT"],
        "placement_frames": counts["PLACE"],
        "opening_frames": counts["OPEN"],
        "controller_readout_present": last is not None,
        "verified_grasps": (
            sum(bool(r.get("grasp_verified")) for r in reports.values())
            if last is not None
            else None
        ),
        "public_invalid_placement_batches": [
            b for b, r in reports.items() if r.get("placement_state") == "invalid"
        ]
        if last is not None
        else None,
        "phase_frames": {str(k): v for k, v in counts.items()},
        "actions_sha256": hashlib.sha256(raw_actions).hexdigest(),
    }


def main():
    study = ROOT / "experiments/2026-11-26-ppo-paired-video-process-r1"
    plan = json.loads((study / "plan.json").read_text())
    groups = {}
    for case in plan["cases"]:
        row = summarize(Path(case["source"]))
        key = case["id"].rsplit("-", 1)[0]
        groups.setdefault(key, {})[case["role"]] = row
    rows = []
    for key, pair in groups.items():
        if set(pair) != {"zero", "ppo"}:
            raise ValueError("Missing closed paired native process")
        zero, ppo = pair["zero"], pair["ppo"]
        fields = [
            "steps",
            "simulated_seconds",
            "eef_path_m",
            "peak_fingertip_force_n",
            "peak_wrist_force_norm_n",
            "source_close_attempts",
            "recovery_runs",
            "recovery_frames",
            "source_alignment_frames",
            "transport_frames",
            "placement_frames",
            "low_tactile_frames_in_lift_transport_place",
        ]
        rows.append(
            {
                "condition": key,
                **pair,
                "ppo_minus_zero": {name: ppo[name] - zero[name] for name in fields},
            }
        )
    result = {
        "scope": "Four deliberately selected diagnostic native pairs; not another full benchmark",
        "source": str(study / "plan.json"),
        "pairs": rows,
        "definitions": {
            "time": "Native steps / pinned20Hz, not wall-clock runtime",
            "eef_path": "Distance across recorded public left-EEF positions",
            "contact": "Public tactile low-contact frames are descriptive; videos and exact geometry replay resolve slipping",
            "force": "Wrist force includes normal loading; do not equate peak alone with collision severity",
        },
        "video_review": "Full exact rendered replays running separately; this public-process table is preliminary",
    }
    (ROOT / "checks/ppo-public-process-comparison-r1.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for row in rows:
        print(
            json.dumps(
                {
                    "condition": row["condition"],
                    "zero_pass": row["zero"]["pass"],
                    "ppo_pass": row["ppo"]["pass"],
                    "delta": row["ppo_minus_zero"],
                }
            )
        )


if __name__ == "__main__":
    main()
