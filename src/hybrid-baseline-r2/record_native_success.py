"""Reproduce a native reset-to-terminal success and save its training episode."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.data.audit import audit_training_dataset
from a3_dual_arm_sim.data.recording import LeRobotV3Recorder
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from egl_device_index import pin_egl_device


class NativeSuccessReplay:
    action_mode = "joint_position"

    def __init__(self, rows, seed):
        self.rows = rows
        self.seed = seed

    def bind_env(self, env):
        self.env = env

    def reset(self, context):
        if context.seed != self.seed:
            raise ValueError("Episode seed differs from the learned trajectory")
        self.step = 0
        self.max_wrist_error_m = 0.0
        self.max_jaw_error = 0.0

    @property
    def finished(self):
        return self.step == len(self.rows)

    def act(self, observation, task=""):
        row = self.rows[self.step]
        if row["step"] != self.step:
            raise ValueError("Learned trajectory steps are not contiguous")
        wrist = np.asarray(observation["observation.eef_pose"][:3])
        wrist_error = float(np.max(np.abs(wrist - np.asarray(row["wrist_xyz"]))))
        jaw_error = abs(float(observation["observation.state"][7]) - row["opening"])
        self.max_wrist_error_m = max(self.max_wrist_error_m, wrist_error)
        self.max_jaw_error = max(self.max_jaw_error, jaw_error)
        target_ids = [i for i in range(self.env.task_config.cookie_count) if self.env.privileged_cookie_in_target(i)]
        if wrist_error > 1e-5 or jaw_error > 5e-5 or target_ids != row["target_ids"]:
            raise ValueError(f"Learned state did not replay at step {self.step}")
        self.step += 1
        return np.asarray(row["action"], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.rollout.read_text())
    expected = source["native_report"]
    seed = source["seed"]
    if not expected["success"] or expected["steps"] > 500:
        raise ValueError("Source must be a native 2×5 success within 500 steps")
    profile = expected["randomization"]["profile"]
    task = source.get("task", "2x5")
    if task != "2x5" or len(source["trace"]) != expected["steps"]:
        raise ValueError("A complete 2×5 policy trace is required")
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    benchmark = make_cookie_benchmark(
        task, profile=profile, source_column=str(expected["source_column"]),
        prompt_style=expected["randomization"]["prompt_style"], max_steps=500,
    )
    renderer = pin_egl_device() if args.record else None
    env = benchmark.create_env(render_cameras=args.record)
    actor = NativeSuccessReplay(source["trace"], seed)
    recorder = None
    repo = f"local/a3-native-assisted-first-grasp-{seed}"
    if args.record:
        recorder = LeRobotV3Recorder(destination, repo_id=repo, fps=benchmark.config.control_hz,
                                     image_height=benchmark.config.image_height, image_width=benchmark.config.image_width,
                                     use_videos=True)
    try:
        episode = benchmark.run_episode(actor, seed, env=env, recorder=recorder)
    finally:
        env.close()
        if recorder is not None:
            recorder.close()
    outcome = asdict(episode)
    keys = ("success", "steps", "cookies_in_source", "cookies_in_target")
    if any(outcome[key] != expected[key] for key in keys) or not actor.finished:
        raise ValueError("Replayed native result differs from the live policy success")
    evidence = {
        "native_report": outcome, "origin_rollout": str(args.rollout), "renderer": renderer,
        "scope": "full_policy_success_from_reset_with_first_grasp_geometry",
        "max_wrist_replay_error_m": actor.max_wrist_error_m, "max_jaw_replay_error": actor.max_jaw_error,
    }
    (destination / "replay-audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if recorder is not None:
        (destination / "collection_summary.json").write_text(json.dumps({
            "schema_version": 2, "task": "cookie_transfer", "target_layout": "2x5",
            "task_instruction": outcome["randomization"]["task_instruction"],
            "stored_action_mode": "joint_position", "use_videos": True,
        }, indent=2) + "\n")
        audit = audit_training_dataset(destination, repo_id=repo)
        if audit["episodes"] != 1 or audit["frames"] != expected["steps"]:
            raise ValueError("Recorded training episode coverage differs from the native benchmark")
        (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
