"""Label retained public RGB from exact fixed-action replay without copying images."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_public_process import read_preserved_bytes
from native_case_closure import complete_receipts, digest
from progress_dataset_sampling import sample_public_frames, split_seed_groups
from progress_physics_labels import offline_progress_labels
from reconstruct_release_guard_actions import ForceVerifiedReplay


def stored_path(path):
    if path.is_file():
        return path
    archive = Path(str(path) + ".gz")
    if not archive.is_file():
        raise FileNotFoundError(path)
    return archive


def logical_digest(path):
    return hashlib.sha256(read_preserved_bytes(path)).hexdigest()


def write_json(path, value):
    content = json.dumps(value, separators=(",", ":")) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def prepare(args):
    if args.dataset.exists():
        raise FileExistsError(args.dataset)
    summary, _ = complete_receipts(args.source)
    source_plan = json.loads((args.source / "plan.json").read_text())
    cases = source_plan["cases"]
    if len(cases) != 100 or len(summary["results"]) != 100:
        raise ValueError("Require the complete hundred-case source cohort")
    splits = split_seed_groups(cases)
    references = set()
    declarations = []
    for case in cases:
        folder = args.source / case["id"]
        frames_path = folder / "frames/public-frames.jsonl"
        frames = [
            json.loads(s)
            for s in read_preserved_bytes(frames_path).decode().splitlines()
        ]
        selected = sample_public_frames(frames)
        references.update(
            stored_path(folder / name)
            for name in (
                "case.json",
                "receipt.json",
                "native-report.json",
                "frames/public-frames.jsonl",
                "frames/executed-actions.jsonl",
            )
        )
        for frame in selected:
            for camera in ("front", "left_wrist", "right_wrist"):
                references.add(folder / "frames" / frame["images"][camera])
        declarations.append(
            {
                "id": case["id"],
                "source": str(folder),
                "task": case["task"],
                "seed": case["seed"],
                "split": splits[case["seed"]],
                "frame_steps": [r["step"] for r in selected],
            }
        )
    args.dataset.mkdir()
    (args.dataset / "cases").mkdir()
    (args.dataset / "logs").mkdir()
    plan = {
        "scope": "Offline current-target supervision from sealed native replay, all hundred source worlds retained",
        "source": str(args.source),
        "source_plan_sha256": digest(args.source / "plan.json"),
        "cases": declarations,
        "workers": args.workers,
        "seed_splits": {str(k): v for k, v in splits.items()},
        "sampling": "At most32 chronological views per episode, includes initial and last retained image",
        "input_contract": "Public RGB paths, robot/EEF/force/history from original public-frames rows; seed/task only dataset bookkeeping",
        "label_contract": "Separate contained/upright/native-valid physical counts; includes prefilled pieces, physical capacities independent of native quota",
        "native_samples_added": 0,
        "copies_images": False,
        "maximum_new_bytes": 10 * 1024 * 1024,
        "minimum_free_gib": 51,
        "benchmark_scope": "Source cohort is development data for future models; validate future generalization on new seeds",
    }
    write_json(args.dataset / "plan.json", plan)
    (args.dataset / "source-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(references))
    )
    files = [
        Path(__file__),
        *(
            Path(__file__).resolve().parents[1] / "target-progress-data-r1" / name
            for name in ("progress_dataset_sampling.py", "progress_physics_labels.py")
        ),
    ]
    (args.dataset / "code-inputs.sha256").write_text(
        "".join(digest(p) + "  " + str(p) + "\n" for p in sorted(files))
    )
    print(
        json.dumps(
            {
                "cases": len(cases),
                "seeds": len(splits),
                "train": sum(c["split"] == "train" for c in declarations),
                "validation": sum(c["split"] == "validation" for c in declarations),
                "source_references": len(references),
            }
        )
    )


class LabelReplay(ForceVerifiedReplay):
    def __init__(self, env, actions, frames):
        super().__init__(env, actions)
        self.frames = frames
        self.samples = []

    def act(self, observation, task=""):
        index = len(self.rows)
        if index in self.frames:
            frame = self.frames[index]
            expected = self.actions[index]
            for key, action_key in (
                ("observation.eef_pose", "eef_pose_public"),
                ("observation.force", "force_public"),
            ):
                np.testing.assert_array_equal(frame[key], expected[action_key])
            self.samples.append(
                {
                    "frame_step": index,
                    "public_phase": expected["executed_phase"],
                    "images": frame["images"],
                    "offline_labels": offline_progress_labels(self.environment),
                }
            )
        return super().act(observation, task)


def collect_case(args, plan):
    declaration = next(c for c in plan["cases"] if c["id"] == args.case)
    folder = Path(declaration["source"])
    output = args.dataset / "cases" / (args.case + ".json")
    if output.exists():
        raise FileExistsError(output)
    names = (
        "case.json",
        "native-report.json",
        "frames/executed-actions.jsonl",
        "frames/public-frames.jsonl",
    )
    sealed = {name: logical_digest(folder / name) for name in names}
    case = json.loads(read_preserved_bytes(folder / "case.json"))
    native = json.loads(read_preserved_bytes(folder / "native-report.json"))[
        "episodes"
    ][0]
    actions = [
        json.loads(s)
        for s in read_preserved_bytes(folder / names[2]).decode().splitlines()
    ]
    if len(actions) != native["steps"]:
        raise ValueError("Truncated native action source")
    steps = set(declaration["frame_steps"])
    frames = {
        r["step"]: r
        for r in (
            json.loads(s)
            for s in read_preserved_bytes(folder / names[3]).decode().splitlines()
        )
        if r["step"] in steps
    }
    benchmark = make_cookie_benchmark(
        case["task"],
        profile=case["profile"],
        protocol="course-v1",
        max_steps=len(actions),
    )
    env = benchmark.create_env(render_cameras=False)
    replay = LabelReplay(env, actions, frames)
    try:
        actual = benchmark.run_episode(replay, case["seed"], env=env)
        error = max(r["wrist_prefix_error"] for r in replay.rows)
        if (
            error != 0
            or replay.max_force_error != 0
            or len(replay.rows) != len(actions)
            or actual.score != native["score"]
            or actual.success != native["success"]
        ):
            raise ValueError("Exact native replay does not match")
        if {r["frame_step"] for r in replay.samples} != steps:
            raise ValueError("Selected image timestamps were not fully labeled")
        if sealed != {name: logical_digest(folder / name) for name in names}:
            raise ValueError("Sealed source changed")
        result = {
            "status": "complete",
            "episode_id": args.case,
            "metadata": {
                "seed": case["seed"],
                "task": case["task"],
                "split": declaration["split"],
            },
            "source": str(folder),
            "public_frames_path": str(folder / names[3]),
            "samples": replay.samples,
            "public_eef_force_error": [error, replay.max_force_error],
            "native_endpoint": {"score": actual.score, "success": actual.success},
            "source_sha256": sealed,
            "collector_sha256": digest(Path(__file__)),
            "native_samples_added": 0,
        }
        if len(json.dumps(result).encode()) > 48 * 1024:
            raise ValueError("Per-case48KiB output bound exceeded")
        write_json(output, result)
        print(
            json.dumps(
                {"id": args.case, "samples": len(replay.samples), "status": "complete"}
            )
        )
    finally:
        env.close()


def collect_all(args, plan):
    subprocess.run(
        ["sha256sum", "-c", str(args.dataset / "code-inputs.sha256")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["sha256sum", "-c", str(args.dataset / "source-inputs.sha256")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    completed = []
    for case in plan["cases"]:
        path = args.dataset / "cases" / (case["id"] + ".json")
        if not path.exists():
            continue
        saved = json.loads(path.read_text())
        if (
            saved["status"] != "complete"
            or saved["episode_id"] != case["id"]
            or saved["collector_sha256"] != digest(Path(__file__))
            or saved["metadata"]["split"] != case["split"]
            or {r["frame_step"] for r in saved["samples"]} != set(case["frame_steps"])
        ):
            raise ValueError("Existing case output is not a verified continuation")
        completed.append(case["id"])
    failures = []

    def run(case):
        log = args.dataset / "logs" / (case["id"] + ".log")
        with log.open("w") as stream:
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(args.dataset),
                    "--case",
                    case["id"],
                ],
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        return case["id"], result.returncode

    pending = [c for c in plan["cases"] if c["id"] not in completed]
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        futures = [pool.submit(run, case) for case in pending]
        for future in as_completed(futures):
            identity, code = future.result()
            (completed if code == 0 else failures).append(identity)
            write_json(
                args.dataset / "status.json",
                {
                    "status": "running",
                    "completed": len(completed),
                    "expected": len(plan["cases"]),
                    "failed": failures,
                },
            )
    total_bytes = sum(p.stat().st_size for p in args.dataset.rglob("*") if p.is_file())
    if total_bytes > plan["maximum_new_bytes"]:
        raise ValueError("Dataset10MiB reference/label budget exceeded")
    write_json(
        args.dataset / "status.json",
        {
            "status": "complete" if not failures else "complete_with_errors",
            "completed": len(completed),
            "expected": len(plan["cases"]),
            "failed": failures,
            "total_new_bytes": total_bytes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case")
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    if args.prepare:
        args.source = args.source.resolve()
        return prepare(args)
    plan = json.loads((args.dataset / "plan.json").read_text())
    if args.case:
        collect_case(args, plan)
    else:
        collect_all(args, plan)


if __name__ == "__main__":
    main()
