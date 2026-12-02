"""Render a declared diagnostic prefix of a sealed native motor trajectory."""
import argparse
import json
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from replay_video import CompressedDiagnostic, VideoReplay, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    args.output.mkdir(exist_ok=False)
    case = json.loads((source / "case.json").read_text())
    native = json.loads((source / "native-report.json").read_text())["episodes"][0]
    path = source / "frames/executed-actions.jsonl"
    source_sha = digest(path)
    full = [json.loads(line) for line in path.read_text().splitlines()]
    if len(full) != native["steps"] or not 0 < args.steps < len(full):
        raise ValueError("Require an explicit proper prefix of a complete native episode")
    if any(row["action_source"] != "final_outer_policy_return" for row in full):
        raise ValueError("Require final motor commands")
    actions = full[:args.steps]
    benchmark = make_cookie_benchmark(case["task"], profile=case["profile"],
                                      protocol="course-v1", max_steps=args.steps)
    env = benchmark.create_env(render_cameras=True)
    actor = VideoReplay(env, actions)
    diagnostic = CompressedDiagnostic(args.output / "video", benchmark.config.control_hz)
    summary = {
        "scope": "Fixed-action diagnostic prefix; not a new benchmark sample or full outcome",
        "source": str(source), "full_source_steps": len(full),
        "full_actions_sha256": source_sha, "requested_prefix_steps": args.steps,
        "status": "running",
    }
    try:
        result = benchmark.run_episode(actor, case["seed"], env=env, diagnostic=diagnostic)
        if len(actor.rows) != args.steps or digest(path) != source_sha:
            raise ValueError("Prefix incomplete or source changed")
        summary.update(status="complete", steps=len(actor.rows),
                       count_at_prefix_end=result.score,
                       max_eef_error=max(row["wrist_prefix_error"] for row in actor.rows),
                       max_force_error=actor.max_force_error)
        if summary["max_eef_error"] != 0 or summary["max_force_error"] != 0:
            raise ValueError("Prefix replay not bit-exact")
    except Exception as error:
        summary.update(status="replay_failed", error=str(error))
        raise
    finally:
        diagnostic.close()
        env.close()
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
