"""Capture exact terminal RGB on CPU, retaining global-seed data partitions."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_public_process import read_preserved_bytes
from native_case_closure import digest
from terminal_progress_receipts import verify_terminal_result

ROOT = Path(__file__).resolve().parents[2]
PILOT_ID = "2x5-basic-1420374289-candidate"


def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temporary.replace(path)


def stored_path(path):
    return path if path.is_file() else Path(str(path) + ".gz")


def source_hashes(folder):
    return {
        name: hashlib.sha256(read_preserved_bytes(folder / name)).hexdigest()
        for name in ("case.json", "native-report.json", "frames/executed-actions.jsonl")
    }


def prepare(args):
    if args.dataset.exists():
        raise FileExistsError(args.dataset)
    parent = ROOT / "experiments/2026-11-28-target-progress-dataset-r2"
    old = json.loads((parent / "plan.json").read_text())
    if len(old["cases"]) != 100:
        raise ValueError("Require all hundred source declarations")
    pilot = ROOT / "experiments/2026-11-28-cpu-terminal-rgb-preflight-r1/output"
    runner = ROOT / "checks/probe_cpu_terminal_rgb.py"
    cases = [
        {k: c[k] for k in ("id", "source", "task", "seed", "split")}
        for c in old["cases"]
    ]
    references = {
        runner,
        parent / "plan.json",
        parent / "source-inputs.sha256",
        ROOT / "src/target-progress-data-r1/progress_physics_labels.py",
        ROOT / "checks/cpu-software-renderer-r1.json",
    }
    for case in cases:
        folder = Path(case["source"])
        references.update(
            stored_path(folder / name)
            for name in (
                "case.json",
                "native-report.json",
                "frames/executed-actions.jsonl",
                "frames/initial-public-front.png",
            )
        )
    pilot_case = next(c for c in cases if c["id"] == PILOT_ID)
    native = json.loads(
        read_preserved_bytes(Path(pilot_case["source"]) / "native-report.json")
    )["episodes"][0]
    verify_terminal_result(
        json.loads((pilot / "result.json").read_text()),
        native,
        digest(runner),
        digest(Path(pilot_case["source"]) / "frames/initial-public-front.png"),
    )
    references.update(pilot.iterdir())
    args.dataset.mkdir()
    for name in ("cases", "logs", "receipts"):
        (args.dataset / name).mkdir()
    plan = {
        "scope": "One exact terminal observation per retained native world; all successes/failures included",
        "parent": str(parent),
        "parent_plan_sha256": digest(parent / "plan.json"),
        "cases": cases,
        "workers": 4,
        "seed_splits": old["seed_splits"],
        "runner": str(runner),
        "runner_sha256": digest(runner),
        "reuse_pilot": {"id": PILOT_ID, "directory": str(pilot)},
        "renderer_environment": {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "LP_NUM_THREADS": "2",
            "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
        },
        "maximum_new_bytes": 10 * 1024 * 1024,
        "per_case_bytes": 64 * 1024,
        "minimum_free_gib": 51,
        "gpu_required": False,
        "supervision": "Exact terminal physical counts and RGB; original seed groups retained; no task/seed/physics actor input",
        "native_samples_added": 0,
        "model_trained": False,
    }
    write_json(args.dataset / "plan.json", plan)
    (args.dataset / "source-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(references))
    )
    files = list(Path(__file__).parent.glob("*.py"))
    (args.dataset / "code-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(files))
    )
    print(
        json.dumps(
            {
                "cases": len(cases),
                "train": sum(c["split"] == "train" for c in cases),
                "validation": sum(c["split"] == "validation" for c in cases),
                "pilot_reused": PILOT_ID,
                "new_bytes_max": plan["maximum_new_bytes"],
            }
        )
    )


def run_case(dataset, plan, case):
    folder = Path(case["source"])
    receipt_path = dataset / "receipts" / (case["id"] + ".json")
    sealed = source_hashes(folder)
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if (
            saved["status"] != "complete"
            or saved["source_sha256"] != sealed
            or saved["id"] != case["id"]
            or saved["split"] != case["split"]
        ):
            raise ValueError("Existing terminal receipt differs")
        output = Path(saved["output_directory"])
    elif case["id"] == plan["reuse_pilot"]["id"]:
        output = Path(plan["reuse_pilot"]["directory"])
    else:
        output = dataset / "cases" / case["id"]
        with (dataset / "logs" / (case["id"] + ".log")).open("w") as log:
            result = subprocess.run(
                [sys.executable, plan["runner"], str(folder), str(output)],
                env={**os.environ, **plan["renderer_environment"]},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            return {
                "id": case["id"],
                "status": "failed",
                "returncode": result.returncode,
            }
    native = json.loads(read_preserved_bytes(folder / "native-report.json"))[
        "episodes"
    ][0]
    result = json.loads((output / "result.json").read_text())
    verify_terminal_result(
        result,
        native,
        plan["runner_sha256"],
        digest(folder / "frames/initial-public-front.png"),
    )
    if sealed != source_hashes(folder):
        raise ValueError("Terminal source changed")
    retired_initial = None
    if case["id"] != plan["reuse_pilot"]["id"]:
        diagnostic = output / "initial-software-front.jpg"
        if diagnostic.exists():
            retired_initial = {
                "sha256": digest(diagnostic),
                "bytes": diagnostic.stat().st_size,
            }
            diagnostic.unlink()
        if (
            sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
            > plan["per_case_bytes"]
        ):
            raise ValueError("Terminal case64KiB budget exceeded")
    receipt = {
        "id": case["id"],
        "status": "complete",
        "seed": case["seed"],
        "split": case["split"],
        "source": str(folder),
        "source_sha256": sealed,
        "output_directory": str(output),
        "result_sha256": digest(output / "result.json"),
        "terminal_images": result["terminal_images"],
        "offline_labels": result["offline_labels"],
        "renderer": result["renderer"],
        "initial_renderer_difference": result["initial_renderer_difference"],
        "native_score": result["native_score"],
        "native_success": result["native_success"],
        "public_eef_force_error": result["public_eef_force_error"],
        "retired_redundant_initial_jpeg": retired_initial,
        "native_samples_added": 0,
    }
    write_json(receipt_path, receipt)
    return {"id": case["id"], "status": "complete"}


def collect(args):
    plan = json.loads((args.dataset / "plan.json").read_text())
    for name in ("source-inputs.sha256", "code-inputs.sha256"):
        subprocess.run(
            ["sha256sum", "-c", str(args.dataset / name)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    pin = subprocess.check_output(
        ["git", "-C", "/data1/zsh/a3_dual_arm_sim", "rev-parse", "HEAD"], text=True
    ).strip()
    if pin != "2c36be484fe4f3eb5abc1c73c03597a887ef68fd":
        raise ValueError("Simulator source changed")
    completed, failed = [], []
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        futures = {
            pool.submit(run_case, args.dataset, plan, case): case["id"]
            for case in plan["cases"]
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                result = {
                    "id": futures[future],
                    "status": "failed",
                    "error": repr(error),
                }
            (completed if result["status"] == "complete" else failed).append(result)
            size = sum(p.stat().st_size for p in args.dataset.rglob("*") if p.is_file())
            write_json(
                args.dataset / "status.json",
                {
                    "status": "running",
                    "completed": len(completed),
                    "expected": len(plan["cases"]),
                    "failed": failed,
                    "new_bytes": size,
                },
            )
    size = sum(p.stat().st_size for p in args.dataset.rglob("*") if p.is_file())
    if size > plan["maximum_new_bytes"]:
        raise ValueError("Terminal dataset10MiB budget exceeded")
    write_json(
        args.dataset / "status.json",
        {
            "status": "complete" if not failed else "complete_with_errors",
            "completed": len(completed),
            "expected": len(plan["cases"]),
            "failed": failed,
            "new_bytes": size,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    if args.prepare:
        prepare(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
