"""Audit which count labels additionally require motion or release information."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark


def geometric_count(arrays, step, environment):
    rotation = arrays["target_rotation"][step].astype(float)
    positions = arrays["cookie_xyz"][step].astype(float)
    relative = (positions - arrays["target_xyz"][step]) @ rotation
    relative_rotation = np.einsum("ij,njk->nik", rotation.T, arrays["cookie_rotation"][step])
    extent = np.abs(relative_rotation) @ environment.COOKIE_HALF_SIZE
    tolerance = environment.CONTACT_CONTAINMENT_TOLERANCE_M
    footprint = np.all(abs(relative[:, :2]) + extent[:, :2]
                       <= environment.TARGET_INNER_HALF_SIZE + tolerance + 1e-6, axis=1)
    bottom = relative[:, 2] - extent[:, 2]
    floor = (environment.config.cookie_transfer.target_floor_z_m
             + environment.config.cookie_transfer.bin_wall_thickness_m / 2)
    height = (bottom >= floor - .003 - 1e-6) & (bottom < environment.TARGET_WALL_HEIGHT + 1e-6)
    if environment.task_config.require_released:
        height &= bottom <= floor + .004 + 1e-6
    limit = np.cos(environment.task_config.max_tilt_rad) - 1e-6
    upright = ((abs(relative_rotation[:, 2, 2]) >= limit)
               | (abs(arrays["cookie_rotation"][step, :, 2, 2]) >= limit))
    return int(np.sum(footprint & height & upright))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("contact", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.audit / "plan.json").read_text())
    contexts = {row["id"]: (Path(row["source"]), args.audit / row["id"]) for row in plan["cases"]}
    contact_summary = json.loads((args.contact / "labels/summary.json").read_text())
    contexts["contact-r2-gaps-validation"] = (Path(contact_summary["source"]), args.contact / "labels")
    rows = [json.loads(line) for line in (args.dataset / "samples.jsonl").read_text().splitlines()]
    prediction_rows = json.loads(args.predictions.read_text())
    predictions = {(row["metadata"]["context"], row["metadata"]["step"]): row["predicted_count"]
                   for row in prediction_rows}
    output_rows = []
    for context, (source, labels) in contexts.items():
        selected = [row for row in rows if row["metadata"]["context"] == context]
        case = json.loads((source / "case.json").read_text())
        benchmark = make_cookie_benchmark(case["task"], profile=case["profile"], protocol="course-v1")
        environment = benchmark.create_env(render_cameras=False)
        try:
            with np.load(labels / "world-geometry.npz", allow_pickle=False) as arrays:
                for row in selected:
                    step = row["metadata"]["step"]
                    count = geometric_count(arrays, step, environment)
                    native = row["label_offline"]["native_valid_target_count"]
                    if count < native:
                        raise ValueError(f"Geometric factor below full native count: {context}/{step}")
                    output_rows.append({"metadata": row["metadata"], "geometric_count": count,
                                        "native_count": native,
                                        "predicted_count": predictions.get((context, step))})
        finally:
            environment.close()
    diagnostic = [row for row in output_rows if row["predicted_count"] is not None]
    report = {
        "scope": "Offline label-factor audit only; full native evaluation remains unchanged",
        "geometric_factor": "Exact native footprint/height/upright tests, float32 reconstruction tolerance1um",
        "omitted_conditions": ["Relative object speed", "Actual finger-release contact"],
        "frames": len(output_rows),
        "different_geometric_and_native": sum(row["geometric_count"] != row["native_count"] for row in output_rows),
        "real_diagnostic_frames": len(diagnostic),
        "prediction_mae_native": float(np.mean([abs(row["predicted_count"] - row["native_count"]) for row in diagnostic])),
        "prediction_mae_geometric": float(np.mean([abs(row["predicted_count"] - row["geometric_count"]) for row in diagnostic])),
        "rows": output_rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
