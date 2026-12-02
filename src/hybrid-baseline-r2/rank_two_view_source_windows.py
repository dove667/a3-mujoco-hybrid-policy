"""Compare first-visible and interior five-cookie windows on saved perception sweeps."""

import argparse
import json
from itertools import groupby
from pathlib import Path


def confirmed(row):
    return row["state"] == "present" and row["count_interval"] == [5, 5]


def two_views_agree(row):
    cameras = {view["camera"] for view in row["views"] if confirmed(view)}
    return {"front", "left_wrist"} <= cameras


def choose_windows(readings, *, use_interior):
    chosen = []
    for column in range(1, 5):
        rows = sorted(
            (row for row in readings if row["column"] == column and confirmed(row)),
            key=lambda row: row["start"],
        )
        if not rows:
            continue
        if not use_interior:
            chosen.append((1, rows[0]))
            continue
        runs = [
            [row for _, row in members]
            for _, members in groupby(enumerate(rows), key=lambda item: item[1]["start"] - item[0])
        ]
        longest = max(runs, key=len)
        chosen.append((len(longest), longest[(len(longest) - 1) // 2]))
    chose_two = sorted(chosen, key=lambda item: (-item[0], item[1]["column"]))[:2]
    return [row for _, row in chose_two]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("audits", type=Path, nargs="+")
    args = parser.parse_args()
    reports = []
    for path in args.audits:
        audit = json.loads(path.read_text())
        readings = audit["readings"]
        if len(readings) != 64:
            raise ValueError(f"Expected all four columns and 16 windows in {path}")
        results = {}
        stereo_readings = [row for row in readings if two_views_agree(row)]
        for label, candidates, use_interior in (
            ("first_visible", readings, False),
            ("interior", readings, True),
            ("two_view_interior", stereo_readings, True),
        ):
            choices = choose_windows(candidates, use_interior=use_interior)
            results[label] = {
                "choices": [{key: row[key] for key in ("column", "start", "measured_native_count")}
                            for row in choices],
                "two_complete_groups": len(choices) == 2 and all(row["measured_native_count"] == 5 for row in choices),
            }
        reports.append({
            "seed": audit["seed"], "task": audit["task"], "profile": audit["profile"],
            **results,
        })
    with args.output.open("x") as stream:
        json.dump(reports, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
