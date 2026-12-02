"""Replay the failed advanced deposit while changing only the target-box pose."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from probe_full_column_deposit_2x5 import FullColumnReplay


class TargetPoseAblation(FullColumnReplay):
    def act(self, observation, task=""):
        if self.step == self.trigger and self.deposit is None:
            wrist = observation["observation.eef_pose"][:3]
            centers = self.env.cookie_positions
            held = np.flatnonzero(
                (centers[:, 2] >= 0.800) & (np.linalg.norm(centers - wrist, axis=1) <= 0.105)
            )
            if len(held) != 5 or any(self.env.privileged_cookie_in_target(i)
                                     for i in range(self.env.task_config.cookie_count)):
                raise ValueError("Expected zero target cookies and five actually held at the fork")
            self.handoff.update(source_payload_ids=held.tolist(), payload_positions_m=centers[held].tolist())
        return super().act(observation, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", choices=("recorded-camera", "native-oracle", "x-only", "y-only", "yaw-only", "half-xy"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    case = folder / "visual-full-column-2x5-screen/691111.json"
    rollout = json.loads(case.read_text())
    scene = rollout["native_report"]["randomization"]
    w, x, y, z = scene["target_bin_quaternion"]
    oracle_yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    true_pose = [*scene["target_bin_position"][:2], oracle_yaw]
    visual_pose = rollout["target_pose_xy_yaw"]
    correction = {
        "recorded-camera": (0, 0, 0), "native-oracle": (1, 1, 1),
        "x-only": (1, 0, 0), "y-only": (0, 1, 0), "yaw-only": (0, 0, 1),
        "half-xy": (0.5, 0.5, 0),
    }[args.pose]
    used_pose = np.asarray(visual_pose) + correction * (np.asarray(true_pose) - visual_pose)
    actor = TargetPoseAblation(rollout, {"step": rollout["placement_start_step"]}, used_pose, 0)
    runner = make_cookie_benchmark(
        "2x5", profile="advanced", source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], max_steps=500,
    )
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(actor, rollout["seed"], env=env)
        scored = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    if args.pose == "recorded-camera" and (
        result.steps != rollout["placement_end_step"] or actor.deposit.transitions != rollout["placement"]["phase_transitions"]
    ):
        raise ValueError("The camera branch did not reproduce the exact intervention")
    output = {
        "case": str(case), "seed": rollout["seed"], "pose_source": args.pose, "pose_error": (
            np.asarray(visual_pose) - true_pose).tolist(),
        "applied_pose_error": (used_pose - true_pose).tolist(),
        "held_ids": actor.handoff["source_payload_ids"], "terminal_ids": scored,
        "steps": result.steps, "source_count": result.cookies_in_source,
        "controller_failure": actor.deposit.failure, "phases": actor.deposit.transitions,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
