"""Replay full or prefix actions with separate offline per-target metrics."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.diagnostics import json_value
from replay_video import CompressedDiagnostic, VideoReplay, digest


class SceneDiagnostic(CompressedDiagnostic):
    def __init__(self, root, fps):
        super().__init__(root, fps)
        self.scene_stream = gzip.open(
            root / "scene-metrics.jsonl.gz", "xt", compresslevel=3
        )

    def add_frame(self, observation, action, info, **kwargs):
        env = kwargs["env"]
        step = self.step
        bins = [env._target_bin_body]
        if getattr(env, "_spare_body", None) is not None:
            bins.append(env._spare_body)
        active = getattr(env, "_active", np.ones(len(env._cookie_bodies), dtype=bool))
        per_target = []
        for body in bins:
            if hasattr(env, "_inside_bin"):
                ids = [
                    i
                    for i in range(len(env._cookie_bodies))
                    if active[i] and env._inside_bin(i, body)
                ]
            else:
                ids = [
                    i
                    for i in range(len(env._cookie_bodies))
                    if env.privileged_cookie_in_target(i)
                ]
            per_target.append(ids)
        metrics = info.get("scenario_metrics")
        if (
            metrics is not None
            and [len(ids) for ids in per_target] != metrics["target_counts"]
        ):
            raise ValueError(
                "Per-target diagnostic differs from native scenario counts"
            )
        record = {
            "step": step,
            "native_score": info["cookies_in_target"],
            "physical_target_ids": per_target,
            "target_positions": [env.data.xpos[body].copy() for body in bins],
            "target_quaternions": [env.data.xquat[body].copy() for body in bins],
            "initially_prefilled_ids": sorted(getattr(env, "_prefilled", set())),
            "scenario_metrics": metrics,
        }
        super().add_frame(observation, action, info, **kwargs)
        self.scene_stream.write(json.dumps(record, default=json_value) + "\n")

    def close(self):
        try:
            super().close()
        finally:
            self.scene_stream.close()


def make_replay_benchmark(case, steps):
    """Use the sealed source evaluator settings while replaying fixed actions."""
    return make_cookie_benchmark(
        case["task"],
        profile=case["profile"],
        protocol="course-v1",
        max_steps=steps,
        box_quota=case.get("box_quota"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    source = args.source.resolve()
    args.output.mkdir(exist_ok=False)
    case = json.loads((source / "case.json").read_text())
    native = json.loads((source / "native-report.json").read_text())["episodes"][0]
    path = source / "frames/executed-actions.jsonl"
    source_sha = digest(path)
    full = [json.loads(line) for line in path.read_text().splitlines()]
    steps = native["steps"] if args.steps is None else args.steps
    if (
        native["seed"] != case["seed"]
        or len(full) != native["steps"]
        or not 0 < steps <= len(full)
        or any(row["action_source"] != "final_outer_policy_return" for row in full)
    ):
        raise ValueError("Require sealed final native commands")
    complete = steps == len(full)
    benchmark = make_replay_benchmark(case, steps)
    env = benchmark.create_env(render_cameras=True)
    actor = VideoReplay(env, full[:steps])
    diagnostic = SceneDiagnostic(args.output / "video", benchmark.config.control_hz)
    result_data = {
        "scope": "Fixed full/prefix actions; per-target metrics are offline only; zero new native samples",
        "source": str(source),
        "actions_sha256": source_sha,
        "full_native_steps": len(full),
        "requested_steps": steps,
        "complete_native_replay": complete,
        "box_quota": case.get("box_quota"),
        "original_native_capacity": native["max_score"],
        "original_native_score": native["score"],
        "original_native_pass": native["success"],
        "status": "running",
    }
    try:
        result = benchmark.run_episode(
            actor, case["seed"], env=env, diagnostic=diagnostic
        )
        if len(actor.rows) != steps or digest(path) != source_sha:
            raise ValueError("Replay prefix or full source changed")
        if complete and (
            result.success != native["success"]
            or result.score != native["score"]
            or result.max_score != native["max_score"]
        ):
            raise ValueError("Full replay outcome differs from original native outcome")
        result_data.update(
            status="complete",
            steps=len(actor.rows),
            diagnostic_score_at_end=result.score,
            diagnostic_pass_at_end=result.success,
            max_eef_error=max(row["wrist_prefix_error"] for row in actor.rows),
            max_force_error=actor.max_force_error,
        )
        if result_data["max_eef_error"] != 0 or result_data["max_force_error"] != 0:
            raise ValueError("Public sensors differ from sealed native trajectory")
    except Exception as error:
        result_data.update(status="replay_failed", error=str(error))
        raise
    finally:
        diagnostic.close()
        env.close()
        (args.output / "summary.json").write_text(
            json.dumps(result_data, indent=2) + "\n"
        )
    print(json.dumps(result_data))


if __name__ == "__main__":
    main()
