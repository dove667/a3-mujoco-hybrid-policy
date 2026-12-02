"""Check the five-cookie tactile detector against successful variable-size expert trips."""

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq
from transport_counter import TransportCounter


VARIANTS = {
    "wider_grip": (0.80, 0.805, 0.5, 4),
    "wider_and_shorter": (0.80, 0.795, 0.30, 3),
}


def sensor_latched(samples, opening, height, contact, hits):
    window = deque(maxlen=hits)
    for step, z, grip, force in samples:
        if z >= height and grip <= opening and force >= contact:
            window.append(step)
            if len(window) == hits and step - window[0] <= 8:
                return True
    return False


def recordings(root):
    frames = defaultdict(list)
    fields = ["episode_index", "frame_index", "observation.eef_pose", "observation.state", "observation.force"]
    for source in sorted((root / "data").rglob("*.parquet")):
        for row in pq.read_table(source, columns=fields).to_pylist():
            frames[row["episode_index"]].append(row)
    with (root / "a3_episode_metadata.jsonl").open() as stream:
        for line in stream:
            meta = json.loads(line)
            if meta["success"] is not True:
                continue
            rows = sorted(frames[meta["episode_index"]], key=lambda row: row["frame_index"])
            if len(rows) != meta["frames"] or any(index != row["frame_index"] for index, row in enumerate(rows)):
                raise ValueError(f"Missing or overlapping frames in {root}/{meta['episode_index']}")
            yield meta, rows


def transport_entries(rows, *, with_geometry=False):
    detector = TransportCounter()
    returning = False
    entries = []
    corridor = []
    last_y = None
    previous_cookies = None
    actual_hits = deque(maxlen=3)
    loaded_from_geometry = False
    for step, row in enumerate(rows):
        observation = row["observation_before"] if with_geometry else row
        eef = observation["observation.eef_pose"][:3]
        _, y, z = eef
        opened = observation["observation.state"][7]
        pads = observation["observation.force"][12:14]
        if y >= 0.24:
            returning = True
            corridor.clear()
            actual_hits.clear()
            loaded_from_geometry = False
        if returning and last_y is not None and 0.17 <= y <= 0.22 and last_y - y >= 0.0003:
            corridor.append((step, z, opened, min(pads)))
            if with_geometry and previous_cookies is not None and any(
                    cookie[2] >= 0.788 and math.dist(cookie, eef) <= 0.075 for cookie in previous_cookies):
                actual_hits.append(step)
                loaded_from_geometry |= len(actual_hits) == 3 and step - actual_hits[0] <= 8
        released = detector.observe(observation, step)
        if returning and y < 0.17:
            returning = False
            supported = [sample for sample in corridor if sample[3] > 0.1]
            entries.append({
                "step": step, "latched_by_existing_detector": bool(detector.loaded or released),
                **{name: sensor_latched(corridor, *values) for name, values in VARIANTS.items()},
                "geometry_load": loaded_from_geometry if with_geometry else None,
                "corridor_frames": len(corridor), "contact_supported_frames": len(supported),
                "max_weak_pad_n": max((sample[3] for sample in corridor), default=None),
                "contact_gripper_range": ([min(sample[2] for sample in supported), max(sample[2] for sample in supported)]
                                          if supported else None),
                "contact_wrist_z_range_m": ([min(sample[1] for sample in supported), max(sample[1] for sample in supported)]
                                            if supported else None),
            })
        last_y = y
        if with_geometry:
            previous_cookies = row["after"]["cookie_positions"]
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--learner-trace", action="append", type=Path, default=[])
    args = parser.parse_args()
    rows = []
    sizes = defaultdict(Counter)
    for root in args.roots:
        for meta, frames in recordings(root):
            scene = meta["randomization"]
            expected = [report["lifted"] for report in scene["grasp_reports"] if not report["skipped"]]
            if sum(expected) != 20 or not all(report["released"] for report in scene["grasp_reports"]):
                raise ValueError(f"Invalid native grasp evidence in {root}/{meta['seed']}")
            detected = transport_entries(frames)
            aligned = len(expected) == len(detected)
            if aligned:
                for n, event in zip(expected, detected, strict=True):
                    sizes[n]["expert_transfers"] += 1
                    sizes[n]["existing_detector_hits"] += event["latched_by_existing_detector"]
                    for name in VARIANTS:
                        sizes[n][f"{name}_hits"] += event[name]
            rows.append({"root": str(root), "seed": meta["seed"], "profile": scene["profile"],
                         "expected_payloads": expected, "entries": detected, "aligned": aligned})
    learner = []
    for trace in args.learner_trace:
        with trace.open() as stream:
            learner.append({
                "trace": str(trace),
                "entries": transport_entries((json.loads(line) for line in stream), with_geometry=True),
            })
    confusion = defaultdict(Counter)
    for row in learner:
        for event in row["entries"]:
            label = "loaded" if event["geometry_load"] else "empty"
            for mode in ("latched_by_existing_detector", *VARIANTS):
                decision = "detected" if event[mode] else "missed"
                confusion[mode][f"{label}_{decision}"] += 1
    print(json.dumps({
        "expert_episodes": len(rows), "aligned_episodes": sum(row["aligned"] for row in rows),
        "by_payload_size": dict(sorted(sizes.items())), "episodes": rows,
        "learner_traces": learner, "learner_confusion": dict(confusion),
    }, indent=2))


if __name__ == "__main__":
    main()
